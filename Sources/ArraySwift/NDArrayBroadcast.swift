//
//  NDArrayBroadcast.swift
//  ArraySwift
//
//  Broadcasting: how two arrays of different shapes are walked together.
//
//  Broadcasting repeats an operand along every dimension where its length is 1.
//  Instead of building the repeated copy, a BroadcastPlan gives such a dimension a
//  stride of 0, so the same source element is simply read again.
//

import Accelerate
import Foundation

// MARK: - Broadcast plan

/// The order in which two broadcast operands are read to fill a row-major result.
///
/// Neighbouring dimensions that both operands store contiguously are merged, so
/// the walk is a short list of long runs, and equal shapes give a single run.
internal struct BroadcastPlan {

  /// A stretch of consecutive result elements with a fixed step in each operand.
  ///
  /// A step is 1 (read consecutive elements) or 0 (repeat one element).
  struct Run {
    let out: Int
    let a: Int
    let b: Int
    let stepA: Int
    let stepB: Int
    let count: Int
  }

  /// Shape of the broadcast result.
  let shape: [Int]

  /// Number of elements in the result.
  let size: Int

  /// Merged dimensions, outermost first, without any of length 1.
  private var lengths: [Int] = []
  private var stepsA: [Int] = []
  private var stepsB: [Int] = []

  /// Plan the broadcast of two shapes. Traps when the shapes are incompatible.
  init(_ shapeA: [Int], _ shapeB: [Int]) {
    let rank = Swift.max(shapeA.count, shapeB.count)
    let paddedA = [Int](repeating: 1, count: rank - shapeA.count) + shapeA
    let paddedB = [Int](repeating: 1, count: rank - shapeB.count) + shapeB

    var resultShape = paddedA
    for d in 0..<rank where paddedA[d] != paddedB[d] {
      precondition(
        paddedA[d] == 1 || paddedB[d] == 1,
        "Cannot broadcast shapes \(shapeA) and \(shapeB)")
      resultShape[d] = paddedA[d] == 1 ? paddedB[d] : paddedA[d]
    }
    shape = resultShape
    size = resultShape.reduce(1, *)

    // Walk from the innermost dimension outwards, tracking each operand's own stride.
    var strideA = 1
    var strideB = 1
    for d in stride(from: rank - 1, through: 0, by: -1) {
      let length = resultShape[d]
      if length != 1 {
        append(
          length: length,
          stepA: paddedA[d] == 1 ? 0 : strideA,
          stepB: paddedB[d] == 1 ? 0 : strideB)
      }
      strideA *= paddedA[d]
      strideB *= paddedB[d]
    }
    lengths.reverse()
    stepsA.reverse()
    stepsB.reverse()
  }

  /// Add the next dimension outwards, merging it into the previous one when both
  /// operands simply continue where that one ends.
  private mutating func append(length: Int, stepA: Int, stepB: Int) {
    if let inner = lengths.last,
      stepA == stepsA[stepsA.count - 1] * inner,
      stepB == stepsB[stepsB.count - 1] * inner
    {
      lengths[lengths.count - 1] = inner * length
      return
    }
    lengths.append(length)
    stepsA.append(stepA)
    stepsB.append(stepB)
  }

  /// Visit every run in result order.
  @inline(__always)
  func forEachRun(_ body: (Run) -> Void) {
    guard size > 0 else { return }
    let innermost = lengths.count - 1
    guard innermost >= 0 else {
      body(Run(out: 0, a: 0, b: 0, stepA: 1, stepB: 1, count: 1))
      return
    }

    let count = lengths[innermost]
    var position = [Int](repeating: 0, count: innermost)
    var out = 0
    var a = 0
    var b = 0
    while true {
      body(
        Run(
          out: out, a: a, b: b,
          stepA: stepsA[innermost], stepB: stepsB[innermost], count: count))
      out += count

      // Advance the outer dimensions like an odometer.
      var d = innermost - 1
      while d >= 0 {
        position[d] += 1
        a += stepsA[d]
        b += stepsB[d]
        if position[d] < lengths[d] { break }
        a -= stepsA[d] * lengths[d]
        b -= stepsB[d] * lengths[d]
        position[d] = 0
        d -= 1
      }
      if d < 0 { return }
    }
  }
}

// MARK: - Element-wise kernels

/// The arithmetic operations that have a dedicated vDSP kernel.
internal enum ArithmeticOperation {
  case add, subtract, multiply, divide
}

/// Apply an arithmetic operation to the real values of two arrays, with broadcasting.
internal func broadcastArithmetic(
  _ operation: ArithmeticOperation, _ a: NDArray, _ b: NDArray
) -> NDArray {
  fillBroadcast(a, b) { pa, pb, out, run in
    let n = vDSP_Length(run.count)
    if run.stepA == 1 && run.stepB == 1 {
      // vDSP_vsubD and vDSP_vdivD take the second operand first.
      switch operation {
      case .add: vDSP_vaddD(pa, 1, pb, 1, out, 1, n)
      case .subtract: vDSP_vsubD(pb, 1, pa, 1, out, 1, n)
      case .multiply: vDSP_vmulD(pa, 1, pb, 1, out, 1, n)
      case .divide: vDSP_vdivD(pb, 1, pa, 1, out, 1, n)
      }
    } else if run.stepB == 0 {
      // One element of b against a run of a.
      switch operation {
      case .add: vDSP_vsaddD(pa, 1, pb, out, 1, n)
      case .subtract:
        var negated = -pb[0]
        vDSP_vsaddD(pa, 1, &negated, out, 1, n)
      case .multiply: vDSP_vsmulD(pa, 1, pb, out, 1, n)
      case .divide: vDSP_vsdivD(pa, 1, pb, out, 1, n)
      }
    } else {
      // One element of a against a run of b.
      switch operation {
      case .add: vDSP_vsaddD(pb, 1, pa, out, 1, n)
      case .subtract:
        var minusOne = -1.0
        vDSP_vsmsaD(pb, 1, &minusOne, pa, out, 1, n)
      case .multiply: vDSP_vsmulD(pb, 1, pa, out, 1, n)
      case .divide: vDSP_svdivD(pa, pb, 1, out, 1, n)
      }
    }
  }
}

/// Raise the real values of `a` to the real values of `b`, with broadcasting.
///
/// vForce is several times faster than `pow` but can miss an exact result by one
/// unit in the last place (71³, for example). Whole-number exponents, where callers
/// expect exact results, therefore use `pow`, or a plain square for exponent 2.
internal func broadcastPower(_ a: NDArray, _ b: NDArray) -> NDArray {
  fillBroadcast(a, b) { pa, pb, out, run in
    var n = Int32(run.count)
    if run.stepB == 0 && pb[0] == 2 {
      vDSP_vsqD(pa, 1, out, 1, vDSP_Length(run.count))
    } else if run.stepB == 0 && pb[0] != pb[0].rounded() {
      vvpows(out, pb, pa, &n)
    } else if run.stepA == 1 && run.stepB == 1
      && (0..<run.count).allSatisfy({ pb[$0] != pb[$0].rounded() })
    {
      vvpow(out, pb, pa, &n)
    } else {
      for i in 0..<run.count { out[i] = pow(pa[i * run.stepA], pb[i * run.stepB]) }
    }
  }
}

/// Combine the real values of two arrays with `operation`, with broadcasting.
@inline(__always)
internal func broadcastMap(
  _ a: NDArray, _ b: NDArray, _ operation: (Double, Double) -> Double
) -> NDArray {
  let plan = BroadcastPlan(a.shape, b.shape)
  return NDArray(shape: plan.shape, data: combine(a.real, b.real, plan, operation))
}

/// Build a `.float64` result by filling one run at a time.
///
/// `kernel` receives pointers already advanced to the start of the run.
@inline(__always)
private func fillBroadcast(
  _ a: NDArray, _ b: NDArray,
  _ kernel: (
    UnsafePointer<Double>, UnsafePointer<Double>, UnsafeMutablePointer<Double>, BroadcastPlan.Run
  ) -> Void
) -> NDArray {
  let plan = BroadcastPlan(a.shape, b.shape)
  // Passing `real` once matters: for integer and bool arrays it converts the whole buffer.
  return NDArray(shape: plan.shape, data: fillRuns(a.real, b.real, plan, kernel))
}

/// Combine two buffers of any element types with `operation`, following `plan`.
@inline(__always)
internal func combine<A, B, Result>(
  _ a: [A], _ b: [B], _ plan: BroadcastPlan, _ operation: (A, B) -> Result
) -> [Result] {
  fillRuns(a, b, plan) { pa, pb, out, run in
    // One loop per kind of run: with a step known in advance the compiler can vectorise.
    if run.stepA == 1 && run.stepB == 1 {
      for i in 0..<run.count { (out + i).initialize(to: operation(pa[i], pb[i])) }
    } else if run.stepB == 0 {
      let repeated = pb[0]
      for i in 0..<run.count { (out + i).initialize(to: operation(pa[i], repeated)) }
    } else {
      let repeated = pa[0]
      for i in 0..<run.count { (out + i).initialize(to: operation(repeated, pb[i])) }
    }
  }
}

/// Allocate a result buffer for `plan` and let `kernel` fill it one run at a time.
///
/// `kernel` receives pointers already advanced to the start of the run.
@inline(__always)
private func fillRuns<A, B, Result>(
  _ a: [A], _ b: [B], _ plan: BroadcastPlan,
  _ kernel: (
    UnsafePointer<A>, UnsafePointer<B>, UnsafeMutablePointer<Result>, BroadcastPlan.Run
  ) -> Void
) -> [Result] {
  [Result](unsafeUninitializedCapacity: plan.size) { out, initialized in
    a.withUnsafeBufferPointer { bufferA in
      b.withUnsafeBufferPointer { bufferB in
        plan.forEachRun { run in
          kernel(
            bufferA.baseAddress! + run.a, bufferB.baseAddress! + run.b,
            out.baseAddress! + run.out, run)
        }
      }
    }
    initialized = plan.size
  }
}

// MARK: - Materialised broadcasting

/// Expand two arrays to their common shape.
///
/// For operations without a strided kernel. An operand that already has the
/// common shape is returned as is, sharing its storage.
internal func broadcast(_ a: NDArray, _ b: NDArray) -> (NDArray, NDArray, [Int]) {
  if a.shape == b.shape { return (a, b, a.shape) }
  let shape = BroadcastPlan(a.shape, b.shape).shape
  return (broadcastTo(a, shape: shape), broadcastTo(b, shape: shape), shape)
}

/// Expand an array to `shape`, preserving its dtype.
internal func broadcastTo(_ array: NDArray, shape: [Int]) -> NDArray {
  if array.shape == shape { return array }
  let plan = BroadcastPlan(array.shape, shape)
  precondition(plan.shape == shape, "Cannot broadcast shape \(array.shape) to \(shape)")

  let storage: ArrayStorage
  switch array.storage {
  case .float64(let d): storage = .float64(expand(d, plan))
  case .int64(let d): storage = .int64(expand(d, plan))
  case .bool(let d): storage = .bool(expand(d, plan))
  case .date(let d): storage = .date(expand(d, plan))
  case .complex128(let re, let im):
    storage = .complex128(real: expand(re, plan), imag: expand(im, plan))
  }
  return NDArray(shape: shape, storage: storage)
}

/// Copy the plan's first operand into result order.
private func expand<Element>(_ source: [Element], _ plan: BroadcastPlan) -> [Element] {
  [Element](unsafeUninitializedCapacity: plan.size) { out, initialized in
    source.withUnsafeBufferPointer { buffer in
      plan.forEachRun { run in
        let destination = out.baseAddress! + run.out
        if run.stepA == 0 {
          destination.initialize(repeating: buffer[run.a], count: run.count)
        } else {
          destination.initialize(from: buffer.baseAddress! + run.a, count: run.count)
        }
      }
    }
    initialized = plan.size
  }
}
