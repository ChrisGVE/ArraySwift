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

  /// Plan the broadcast of two or three shapes.
  ///
  /// Without a third operand `shapeC` is empty, which behaves like a single element.
  ///
  /// - Throws: `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  init(_ shapeA: [Int], _ shapeB: [Int], _ shapeC: [Int] = []) throws {
    guard let shapeAB = Self.commonShape(shapeA, shapeB),
      let shape = Self.commonShape(shapeAB, shapeC)
    else {
      let shapes = shapeC.isEmpty ? [shapeA, shapeB] : [shapeA, shapeB, shapeC]
      throw NDArrayError.broadcastFailure(shapes: shapes)
    }
    self.shape = shape
    size = try NDArray.checkedElementCount(of: shape, operation: "broadcast")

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

  /// The shape two operands broadcast to, or `nil` if the shapes are incompatible.
  static func commonShape(_ shapeA: [Int], _ shapeB: [Int]) -> [Int]? {
    if shapeA == shapeB { return shapeA }
    let (longer, shorter) = shapeA.count >= shapeB.count ? (shapeA, shapeB) : (shapeB, shapeA)
    // Shapes align at their last dimension; the shorter one has 1s in front.
    let offset = longer.count - shorter.count
    var result = longer
    for (d, length) in shorter.enumerated() where length != longer[offset + d] {
      guard length == 1 || longer[offset + d] == 1 else { return nil }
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
internal enum ArithmeticOperation: String {
  case add, subtract, multiply, divide
}

/// Apply an arithmetic operation to the real values of two arrays, with broadcasting.
internal func broadcastArithmetic(
  _ operation: ArithmeticOperation, _ a: NDArray, _ b: NDArray
) throws -> NDArray {
  try fillBroadcast(a, b) { pa, pb, out, run in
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
      // vDSP_vsdivD multiplies by the reciprocal, which rounds differently.
      case .divide: vDSP_vdivD(pb, 0, pa, 1, out, 1, n)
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
internal func broadcastPower(_ a: NDArray, _ b: NDArray) throws -> NDArray {
  try fillBroadcast(a, b) { pa, pb, out, run in
    if run.stepB == 0 && pb[0] == 2 {
      vDSP_vsqD(pa, 1, out, 1, vDSP_Length(run.count))
    } else if run.stepB == 0 && pb[0] != pb[0].rounded() {
      inVForcePieces(of: run.count) { vvpows(out + $0, pb, pa + $0, &$1) }
    } else if run.stepA == 1 && run.stepB == 1
      && (0..<run.count).allSatisfy({ pb[$0] != pb[$0].rounded() })
    {
      inVForcePieces(of: run.count) { vvpow(out + $0, pb + $0, pa + $0, &$1) }
    } else {
      for i in 0..<run.count { out[i] = pow(pa[i * run.stepA], pb[i * run.stepB]) }
    }
  }
}

/// Call `body` for one piece after another of a run of `count` elements.
///
/// vForce takes its element count as an `Int32`, so it cannot handle a longer run at once.
/// `body` receives the start of the piece and its length.
@inline(__always)
internal func inVForcePieces(
  of count: Int, limit: Int = Int(Int32.max), _ body: (Int, inout Int32) -> Void
) {
  var start = 0
  while start < count {
    var length = Int32(Swift.min(count - start, limit))
    body(start, &length)
    start += Int(length)
  }
}

/// The angle of each point (`x`, `y`), from the real values of two arrays, with broadcasting.
internal func broadcastArctan2(_ y: NDArray, _ x: NDArray) throws -> NDArray {
  try fillBroadcast(y, x) { py, px, out, run in
    // vForce has no scalar form, but may write over its input. A repeated element is
    // therefore spread over the output first.
    if run.stepA == 0 {
      out.update(repeating: py[0], count: run.count)
      inVForcePieces(of: run.count) { vvatan2(out + $0, out + $0, px + $0, &$1) }
    } else if run.stepB == 0 {
      out.update(repeating: px[0], count: run.count)
      inVForcePieces(of: run.count) { vvatan2(out + $0, py + $0, out + $0, &$1) }
    } else {
      inVForcePieces(of: run.count) { vvatan2(out + $0, py + $0, px + $0, &$1) }
    }
  }
}

/// Combine the real values of two arrays with `operation`, with broadcasting.
@inline(__always)
internal func broadcastMap(
  _ a: NDArray, _ b: NDArray, _ operation: (Double, Double) -> Double
) throws -> NDArray {
  let plan = try BroadcastPlan(a.shape, b.shape)
  return NDArray(shape: plan.shape, storage: .float64(combine(a.real, b.real, plan, operation)))
}

/// Combine two `.int64` or `.bool` arrays into an `.int64` one, with broadcasting.
@inline(__always)
internal func broadcastWholeNumbers(
  _ a: NDArray, _ b: NDArray, _ operation: (Int64, Int64) -> Int64
) throws -> NDArray {
  let plan = try BroadcastPlan(a.shape, b.shape)
  let result = combine(a.wholeNumbers, b.wholeNumbers, plan, operation)
  return NDArray(shape: plan.shape, storage: .int64(result))
}

/// The quotient rounded toward negative infinity, computed as NumPy does.
///
/// Rounding `dividend / divisor` directly is wrong when that division rounds up to a
/// whole number: 1 // 0.1 is 9, because 0.1 is stored slightly above one tenth.
internal func floorQuotient(_ dividend: Double, _ divisor: Double) -> Double {
  if divisor == 0 { return dividend / divisor }
  let remainder = dividend.truncatingRemainder(dividingBy: divisor)
  var quotient = (dividend - remainder) / divisor
  if remainder != 0 && (remainder < 0) != (divisor < 0) { quotient -= 1 }
  // A zero takes the sign of the exact quotient.
  if quotient == 0 { return Double(signOf: dividend / divisor, magnitudeOf: 0) }
  // The quotient is whole except for the rounding of the division above.
  let whole = quotient.rounded(.down)
  return quotient - whole > 0.5 ? whole + 1 : whole
}

/// The quotient of two whole numbers rounded toward negative infinity, as NumPy gives it.
///
/// Dividing by 0, or `Int64.min` by -1, would stop the program. The first gives 0, and the
/// second wraps.
internal func floorQuotient(_ dividend: Int64, _ divisor: Int64) -> Int64 {
  if divisor == 0 { return 0 }
  if divisor == -1 { return 0 &- dividend }
  let (quotient, remainder) = dividend.quotientAndRemainder(dividingBy: divisor)
  return remainder != 0 && (remainder < 0) != (divisor < 0) ? quotient - 1 : quotient
}

/// The remainder of a division rounded toward zero, which has the sign of the dividend.
///
/// The remainder by 0 is 0, as in NumPy. By -1 it always is, but the processor would stop
/// the program for `Int64.min`.
internal func truncatedRemainder(_ dividend: Int64, _ divisor: Int64) -> Int64 {
  divisor == 0 || divisor == -1 ? 0 : dividend % divisor
}

/// The remainder of a division rounded toward negative infinity, which has the sign of the
/// divisor. The remainder by 0 is 0, as in NumPy.
internal func floorRemainder(_ dividend: Int64, _ divisor: Int64) -> Int64 {
  let remainder = truncatedRemainder(dividend, divisor)
  return remainder != 0 && (remainder < 0) != (divisor < 0) ? remainder + divisor : remainder
}

/// The remainder of a division rounded toward negative infinity, which has the sign of the
/// divisor, also if it is zero. The remainder by 0 is `NaN`.
internal func floorRemainder(_ dividend: Double, _ divisor: Double) -> Double {
  let remainder = dividend.truncatingRemainder(dividingBy: divisor)
  if remainder == 0 { return Double(signOf: divisor, magnitudeOf: 0) }
  return (remainder < 0) != (divisor < 0) ? remainder + divisor : remainder
}

/// A whole number to a power that is not negative. A result that does not fit wraps.
internal func wrappingPower(_ base: Int64, _ exponent: Int64) -> Int64 {
  var result: Int64 = 1
  var square = base
  var remaining = exponent
  while remaining > 0 {
    if remaining & 1 == 1 { result = result &* square }
    square = square &* square
    remaining >>= 1
  }
  return result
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
) throws -> NDArray {
  let plan = try BroadcastPlan(a.shape, b.shape)
  // Passing `real` once matters: for integer and bool arrays it converts the whole buffer.
  return NDArray(shape: plan.shape, storage: .float64(fillRuns(a.real, b.real, plan, kernel)))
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

/// Test pairs of elements of two buffers with `predicate`, following `plan`.
@inline(__always)
internal func combineIntoTruth<A, B>(
  _ a: [A], _ b: [B], _ plan: BroadcastPlan, _ predicate: (A, B) -> Bool
) -> NDArray {
  NDArray(
    shape: plan.shape, storage: .bool(combine(a, b, plan) { predicate($0, $1) ? 1 : 0 }))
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
) throws -> NDArray {
  let plan = try BroadcastPlan(a.shape, b.shape)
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
        // vDSP_zvdivD divides by the squared modulus, which overflows for large numbers.
        for i in 0..<run.count {
          (out.realp[i], out.imagp[i]) = complexQuotient(
            pa.element(at: i * run.stepA), pb.element(at: i * run.stepB))
        }
      }
    }
  }
}

/// The quotient of two complex numbers, computed as NumPy does.
///
/// Smith's algorithm divides by the larger part of the divisor first, so nothing overflows
/// that fits in the result (R. L. Smith, "Algorithm 116: Complex division", Communications
/// of the ACM 5(8), 1962). Dividing by zero divides both parts by it.
@inline(__always)
internal func complexQuotient(
  _ a: (re: Double, im: Double), _ b: (re: Double, im: Double)
) -> (Double, Double) {
  if abs(b.re) >= abs(b.im) {
    if b.re == 0 { return (a.re / abs(b.re), a.im / abs(b.re)) }
    let ratio = b.im / b.re
    let scale = 1 / (b.re + b.im * ratio)
    return ((a.re + a.im * ratio) * scale, (a.im - a.re * ratio) * scale)
  }
  let ratio = b.re / b.im
  let scale = 1 / (b.im + b.re * ratio)
  return ((a.re * ratio + a.im) * scale, (a.im * ratio - a.re) * scale)
}

/// Combine two `.complex128` arrays into a complex result with `operation`, with broadcasting.
@inline(__always)
internal func broadcastComplexMap(
  _ a: NDArray, _ b: NDArray,
  _ operation: ((re: Double, im: Double), (re: Double, im: Double)) -> (Double, Double)
) throws -> NDArray {
  let plan = try BroadcastPlan(a.shape, b.shape)
  return makeComplexArray(shape: plan.shape) { result in
    forEachComplexRun(a, b, plan) { pa, pb, run in
      for i in 0..<run.count {
        (result.realp[run.out + i], result.imagp[run.out + i]) = operation(
          pa.element(at: i * run.stepA), pb.element(at: i * run.stepB))
      }
    }
  }
}

/// Test pairs of elements of two `.complex128` arrays, following `plan`.
@inline(__always)
internal func combineComplexIntoTruth(
  _ a: NDArray, _ b: NDArray, _ plan: BroadcastPlan,
  _ predicate: ((re: Double, im: Double), (re: Double, im: Double)) -> Bool
) -> NDArray {
  let result = [UInt8](unsafeUninitializedCapacity: plan.size) { out, initialized in
    forEachComplexRun(a, b, plan) { pa, pb, run in
      for i in 0..<run.count {
        let holds = predicate(pa.element(at: i * run.stepA), pb.element(at: i * run.stepB))
        out[run.out + i] = holds ? 1 : 0
      }
    }
    initialized = plan.size
  }
  return NDArray(shape: plan.shape, storage: .bool(result))
}

/// Whether `a` comes before `b` in the order that NumPy gives complex numbers.
///
/// The real parts decide, and the imaginary parts if those are equal. A number with `NaN`
/// in either part comes neither before nor after any other.
internal func precedes(_ a: (re: Double, im: Double), _ b: (re: Double, im: Double)) -> Bool {
  a.re < b.re ? !a.im.isNaN && !b.im.isNaN : a.re == b.re && a.im < b.im
}

/// Whether `a` comes before `b` or equals it, in the order of ``precedes(_:_:)``.
internal func precedesOrEquals(
  _ a: (re: Double, im: Double), _ b: (re: Double, im: Double)
) -> Bool {
  a.re < b.re ? !a.im.isNaN && !b.im.isNaN : a.re == b.re && a.im <= b.im
}

/// Whether `a` comes before `b` when sorting, which puts `NaN` last.
internal func sortsBefore(_ a: Double, _ b: Double) -> Bool {
  a < b || b.isNaN && !a.isNaN
}

/// Whether `a` comes before `b` when sorting, which puts numbers with `NaN` last.
///
/// As in NumPy, those with `NaN` in the imaginary part only come first among them, ordered by
/// their real parts. Then come those with `NaN` in the real part only, ordered by their
/// imaginary parts, and at last those with `NaN` in both.
internal func sortsBefore(
  _ a: (re: Double, im: Double), _ b: (re: Double, im: Double)
) -> Bool {
  if a.im.isNaN != b.im.isNaN, a.re.isNaN == b.re.isNaN { return b.im.isNaN }
  if a.re == b.re || a.re.isNaN && b.re.isNaN { return a.im < b.im }
  return sortsBefore(a.re, b.re)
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
internal func broadcastSelect(_ condition: NDArray, _ x: NDArray, _ y: NDArray) throws -> NDArray {
  let plan = try BroadcastPlan(condition.shape, x.shape, y.shape)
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
    return NDArray(shape: plan.shape, storage: .float64(select(x.real, y.real)))
  }
  let (x, y) = (x.promoteToComplex(), y.promoteToComplex())
  return NDArray(
    shape: plan.shape,
    storage: .complex128(real: select(x.real, y.real), imag: select(x.imag!, y.imag!)))
}

/// Fill one run of a conditional selection.
@inline(__always)
private func selectRun(
  _ choosesX: UnsafePointer<UInt8>, _ x: UnsafePointer<Double>, _ y: UnsafePointer<Double>,
  _ out: UnsafeMutablePointer<Double>, _ run: BroadcastPlan.Run
) {
  @inline(__always)
  func fill(_ stepA: Int, _ stepB: Int, _ stepC: Int) {
    for i in 0..<run.count {
      // Read both values first: a branch on arbitrary conditions predicts badly. The
      // products stay within the buffers, so they need no overflow check.
      let (fromX, fromY) = (x[i &* stepB], y[i &* stepC])
      out[i] = choosesX[i &* stepA] != 0 ? fromX : fromY
    }
  }
  // With constant steps the compiler can vectorise the loop.
  if run.stepA == 1 && run.stepB == 1 && run.stepC == 1 {
    fill(1, 1, 1)
  } else {
    fill(run.stepA, run.stepB, run.stepC)
  }
}
