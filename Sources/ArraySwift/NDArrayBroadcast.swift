//
//  NDArrayBroadcast.swift
//  ArraySwift
//
//  Broadcasting: how arrays of different shapes are walked together.
//
//  Broadcasting repeats an operand along every dimension where its length is 1.
//  Instead of building the repeated copy, a BroadcastPlan gives such a dimension a
//  stride of 0, so the same source element is simply read again.
//

import Accelerate
import Foundation

// MARK: - Broadcast plan

/// The order in which two or three broadcast operands are read to fill a row-major result.
///
/// Neighbouring dimensions that all operands store contiguously are merged, so
/// the walk is a short list of long runs, and equal shapes give a single run.
internal struct BroadcastPlan {

  /// A stretch of consecutive result elements with a fixed step in each operand.
  ///
  /// A step is 1 (read consecutive elements) or 0 (repeat one element).
  struct Run {
    let out: Int
    let a: Int
    let b: Int
    let c: Int
    let stepA: Int
    let stepB: Int
    let stepC: Int
    let count: Int
  }

  /// Shape of the broadcast result.
  let shape: [Int]

  /// Number of elements in the result.
  let size: Int

  /// A dimension of the result, and how far one step along it moves each operand.
  private struct Dimension {
    var length: Int
    let stepA: Int
    let stepB: Int
    let stepC: Int
  }

  /// Merged dimensions, innermost first, without any of length 1.
  private var dimensions: [Dimension] = []

  /// Plan the broadcast of two or three shapes. Traps when they are incompatible.
  ///
  /// Without a third operand `shapeC` is empty, which behaves like a single element.
  init(_ shapeA: [Int], _ shapeB: [Int], _ shapeC: [Int] = []) {
    shape = Self.commonShape(Self.commonShape(shapeA, shapeB), shapeC)
    size = shape.reduce(1, *)

    // Walk from the innermost dimension outwards, tracking each operand's own stride.
    var strideA = 1
    var strideB = 1
    var strideC = 1
    for (fromEnd, length) in shape.reversed().enumerated() {
      let lengthA = Self.length(of: shapeA, fromEnd: fromEnd)
      let lengthB = Self.length(of: shapeB, fromEnd: fromEnd)
      let lengthC = Self.length(of: shapeC, fromEnd: fromEnd)
      if length != 1 {
        append(
          Dimension(
            length: length,
            stepA: lengthA == 1 ? 0 : strideA,
            stepB: lengthB == 1 ? 0 : strideB,
            stepC: lengthC == 1 ? 0 : strideC))
      }
      strideA *= lengthA
      strideB *= lengthB
      strideC *= lengthC
    }
  }

  /// The length of a dimension counted from the last one; 1 where the shape has none.
  private static func length(of shape: [Int], fromEnd: Int) -> Int {
    fromEnd < shape.count ? shape[shape.count - 1 - fromEnd] : 1
  }

  /// The shape two operands broadcast to. Traps when the shapes are incompatible.
  private static func commonShape(_ shapeA: [Int], _ shapeB: [Int]) -> [Int] {
    if shapeA == shapeB { return shapeA }
    let (longer, shorter) = shapeA.count >= shapeB.count ? (shapeA, shapeB) : (shapeB, shapeA)
    // Shapes align at their last dimension; the shorter one has 1s in front.
    let offset = longer.count - shorter.count
    var result = longer
    for (d, length) in shorter.enumerated() where length != longer[offset + d] {
      precondition(
        length == 1 || longer[offset + d] == 1,
        "Cannot broadcast shapes \(shapeA) and \(shapeB)")
      if longer[offset + d] == 1 { result[offset + d] = length }
    }
    return result
  }

  /// Add the next dimension outwards, merging it into the previous one when all
  /// operands simply continue where that one ends.
  private mutating func append(_ outer: Dimension) {
    if let inner = dimensions.last,
      outer.stepA == inner.stepA * inner.length,
      outer.stepB == inner.stepB * inner.length,
      outer.stepC == inner.stepC * inner.length
    {
      dimensions[dimensions.count - 1].length *= outer.length
    } else {
      dimensions.append(outer)
    }
  }

  /// Visit every run in result order.
  @inline(__always)
  func forEachRun(_ body: (Run) -> Void) {
    guard size > 0 else { return }
    guard let innermost = dimensions.first else {
      body(Run(out: 0, a: 0, b: 0, c: 0, stepA: 1, stepB: 1, stepC: 1, count: 1))
      return
    }

    var position = [Int](repeating: 0, count: dimensions.count)
    var out = 0
    var a = 0
    var b = 0
    var c = 0
    while true {
      body(
        Run(
          out: out, a: a, b: b, c: c,
          stepA: innermost.stepA, stepB: innermost.stepB, stepC: innermost.stepC,
          count: innermost.length))
      out += innermost.length

      // Advance the outer dimensions like an odometer.
      var d = 1
      while d < dimensions.count {
        let dimension = dimensions[d]
        position[d] += 1
        a += dimension.stepA
        b += dimension.stepB
        c += dimension.stepC
        if position[d] < dimension.length { break }
        a -= dimension.stepA * dimension.length
        b -= dimension.stepB * dimension.length
        c -= dimension.stepC * dimension.length
        position[d] = 0
        d += 1
      }
      if d == dimensions.count { return }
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
      for i in 0..<run.count { out[i] = operation(pa[i], pb[i]) }
    } else if run.stepB == 0 {
      let repeated = pb[0]
      for i in 0..<run.count { out[i] = operation(pa[i], repeated) }
    } else {
      let repeated = pa[0]
      for i in 0..<run.count { out[i] = operation(repeated, pb[i]) }
    }
  }
}

/// Allocate a result buffer for `plan` and let `kernel` fill it one run at a time.
///
/// `kernel` receives pointers already advanced to the start of the run. It may assign
/// to the uninitialised result, because every element type here is a plain number.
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

// MARK: - Complex kernels

/// Apply an arithmetic operation to two `.complex128` arrays, with broadcasting.
///
/// The vector kernels take a step per operand, so a repeated element is a step of 0.
internal func broadcastComplexArithmetic(
  _ operation: ArithmeticOperation, _ a: NDArray, _ b: NDArray
) -> NDArray {
  let plan = BroadcastPlan(a.shape, b.shape)
  return makeComplexArray(shape: plan.shape) { result in
    forEachComplexRun(a, b, plan) { pa, pb, run in
      var (pa, pb) = (pa, pb)
      var out = result.advanced(by: run.out)
      let n = vDSP_Length(run.count)
      switch operation {
      case .add: vDSP_zvaddD(&pa, run.stepA, &pb, run.stepB, &out, 1, n)
      case .subtract: vDSP_zvsubD(&pa, run.stepA, &pb, run.stepB, &out, 1, n)
      case .multiply: vDSP_zvmulD(&pa, run.stepA, &pb, run.stepB, &out, 1, n, 1)
      case .divide:
        // vDSP_zvdivD takes the divisor first.
        vDSP_zvdivD(&pb, run.stepB, &pa, run.stepA, &out, 1, n)
      }
    }
  }
}

/// Combine two `.complex128` arrays into a complex result with `operation`, with broadcasting.
@inline(__always)
internal func broadcastComplexMap(
  _ a: NDArray, _ b: NDArray,
  _ operation: ((re: Double, im: Double), (re: Double, im: Double)) -> (Double, Double)
) -> NDArray {
  let plan = BroadcastPlan(a.shape, b.shape)
  return makeComplexArray(shape: plan.shape) { result in
    forEachComplexRun(a, b, plan) { pa, pb, run in
      for i in 0..<run.count {
        (result.realp[run.out + i], result.imagp[run.out + i]) = operation(
          pa.element(at: i * run.stepA), pb.element(at: i * run.stepB))
      }
    }
  }
}

/// Test pairs of elements of two `.complex128` arrays, giving 1.0 or 0.0, with broadcasting.
@inline(__always)
internal func broadcastComplexCompare(
  _ a: NDArray, _ b: NDArray,
  _ predicate: ((re: Double, im: Double), (re: Double, im: Double)) -> Bool
) -> NDArray {
  let plan = BroadcastPlan(a.shape, b.shape)
  let result = [Double](unsafeUninitializedCapacity: plan.size) { out, initialized in
    forEachComplexRun(a, b, plan) { pa, pb, run in
      for i in 0..<run.count {
        let holds = predicate(pa.element(at: i * run.stepA), pb.element(at: i * run.stepB))
        out[run.out + i] = holds ? 1.0 : 0.0
      }
    }
    initialized = plan.size
  }
  return NDArray(shape: plan.shape, data: result)
}

/// Visit the runs of two `.complex128` arrays.
///
/// `body` receives pointers already advanced to the start of the run.
@inline(__always)
private func forEachComplexRun(
  _ a: NDArray, _ b: NDArray, _ plan: BroadcastPlan,
  _ body: (DSPDoubleSplitComplex, DSPDoubleSplitComplex, BroadcastPlan.Run) -> Void
) {
  withSplitComplex(a) { splitA in
    withSplitComplex(b) { splitB in
      plan.forEachRun { run in
        body(splitA.advanced(by: run.a), splitB.advanced(by: run.b), run)
      }
    }
  }
}

/// Give `body` read-only access to the buffers of a `.complex128` array in vDSP's form.
///
/// vDSP declares the pointers mutable although its inputs are only read.
@inline(__always)
internal func withSplitComplex<Result>(
  _ array: NDArray, _ body: (DSPDoubleSplitComplex) -> Result
) -> Result {
  guard case .complex128(let re, let im) = array.storage else {
    preconditionFailure("withSplitComplex requires a complex128 array")
  }
  return re.withUnsafeBufferPointer { bufferRe in
    im.withUnsafeBufferPointer { bufferIm in
      body(
        DSPDoubleSplitComplex(
          realp: UnsafeMutablePointer(mutating: bufferRe.baseAddress!),
          imagp: UnsafeMutablePointer(mutating: bufferIm.baseAddress!)))
    }
  }
}

/// Build a `.complex128` array whose buffers `fill` must write completely.
@inline(__always)
internal func makeComplexArray(
  shape: [Int], _ fill: (DSPDoubleSplitComplex) -> Void
) -> NDArray {
  let size = shape.reduce(1, *)
  var im: [Double] = []
  let re = [Double](unsafeUninitializedCapacity: size) { bufferRe, initializedRe in
    im = [Double](unsafeUninitializedCapacity: size) { bufferIm, initializedIm in
      fill(DSPDoubleSplitComplex(realp: bufferRe.baseAddress!, imagp: bufferIm.baseAddress!))
      initializedIm = size
    }
    initializedRe = size
  }
  return NDArray(shape: shape, storage: .complex128(real: re, imag: im))
}

extension DSPDoubleSplitComplex {

  /// The same buffers, starting `offset` elements later.
  fileprivate func advanced(by offset: Int) -> DSPDoubleSplitComplex {
    DSPDoubleSplitComplex(realp: realp + offset, imagp: imagp + offset)
  }

  /// The complex number at `index`.
  fileprivate func element(at index: Int) -> (re: Double, im: Double) {
    (realp[index], imagp[index])
  }
}

// MARK: - Conditional selection

/// Take `x` where `condition` is non-zero and `y` elsewhere, with broadcasting.
///
/// The result is complex if `x` or `y` is, and `.float64` otherwise.
internal func broadcastSelect(_ condition: NDArray, _ x: NDArray, _ y: NDArray) -> NDArray {
  let plan = BroadcastPlan(condition.shape, x.shape, y.shape)
  let choosesX = condition.truthValues

  func select(_ x: [Double], _ y: [Double]) -> [Double] {
    [Double](unsafeUninitializedCapacity: plan.size) { out, initialized in
      choosesX.withUnsafeBufferPointer { choosesX in
        x.withUnsafeBufferPointer { x in
          y.withUnsafeBufferPointer { y in
            plan.forEachRun { run in
              selectRun(
                choosesX.baseAddress! + run.a, x.baseAddress! + run.b, y.baseAddress! + run.c,
                out.baseAddress! + run.out, run)
            }
          }
        }
      }
      initialized = plan.size
    }
  }

  guard x.isComplex || y.isComplex else {
    return NDArray(shape: plan.shape, data: select(x.real, y.real))
  }
  let (x, y) = (x.promoteToComplex(), y.promoteToComplex())
  return NDArray.complexArray(
    shape: plan.shape, real: select(x.real, y.real), imag: select(x.imag!, y.imag!))
}

/// Fill one run of a conditional selection.
@inline(__always)
private func selectRun(
  _ choosesX: UnsafePointer<Bool>, _ x: UnsafePointer<Double>, _ y: UnsafePointer<Double>,
  _ out: UnsafeMutablePointer<Double>, _ run: BroadcastPlan.Run
) {
  @inline(__always)
  func fill(_ stepA: Int, _ stepB: Int, _ stepC: Int) {
    for i in 0..<run.count {
      // Read both values first: a branch on arbitrary conditions predicts badly. The
      // products stay within the buffers, so they need no overflow check.
      let (fromX, fromY) = (x[i &* stepB], y[i &* stepC])
      out[i] = choosesX[i &* stepA] ? fromX : fromY
    }
  }
  // With constant steps the compiler can vectorise the loop.
  if run.stepA == 1 && run.stepB == 1 && run.stepC == 1 {
    fill(1, 1, 1)
  } else {
    fill(run.stepA, run.stepB, run.stepC)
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
