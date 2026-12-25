//
//  NDArrayNoTrapTests.swift
//  ArraySwiftTests
//
//  Calls every function with arrays of every dtype and of many shapes, and with arguments that
//  suit few of them. Each call must return or throw: one that stops the program ends the test
//  run. What a call returns or throws is the subject of the other tests.
//

import XCTest
@testable import ArraySwift

final class NDArrayNoTrapTests: XCTestCase {

    private static let shapes: [[Int]] = [
        [], [0], [1], [3], [4], [0, 3], [3, 0], [1, 1], [1, 3], [3, 1], [2, 3], [3, 3],
        [0, 0], [2, 0, 3], [1, 2, 3], [2, 3, 1, 2],
    ]

    private static let numbers: [Double] = [
        0, -0.0, 1, -1, 0.5, 2, -3, 64, 1e19, -1e19, 1e300, .nan, .infinity, -.infinity,
        .greatestFiniteMagnitude, .leastNonzeroMagnitude,
    ]

    private static let integers = [0, 1, -1, 2, -2, 3, 5, -7, 1 << 40, .max, .min]

    private static let axes = [0, 1, 2, -1, -3, 9, .max, .min]

    /// Arrays of every dtype and shape, with zeros, infinities, NaN and the largest integers.
    private func arrays(of shapes: [[Int]] = shapes) throws -> [NDArray] {
        let values: [Double] = [1, -2.5, 0, .infinity, .nan, 7, -.infinity, 1e300, 0.5, 3, -0.0, 9]
        let integers: [Int64] = [3, 0, -1, .max, .min, 7, 2, 5, -8, 1, 0, 4]
        return try shapes.flatMap { shape -> [NDArray] in
            let count = shape.reduce(1, *)
            let real = Array(values.prefix(count))
            return try [
                NDArray(shape: shape, data: real),
                NDArray.complexArray(shape: shape, real: real, imag: real.reversed()),
                NDArray(shape: shape, int64Data: Array(integers.prefix(count))),
                NDArray(shape: shape, boolData: integers.prefix(count).map { $0 % 2 == 0 }),
                NDArray(shape: shape, dateIntervals: real),
            ]
        }
    }

    // MARK: - One array

    private let functions: [(String, (NDArray) throws -> Any)] = [
        ("abs", { try $0.abs() }), ("angle", { try $0.angle() }), ("arccos", { try $0.arccos() }),
        ("arccosh", { try $0.arccosh() }), ("arcsin", { try $0.arcsin() }),
        ("arcsinh", { try $0.arcsinh() }), ("arctan", { try $0.arctan() }),
        ("arctanh", { try $0.arctanh() }), ("ceil", { try $0.ceil() }),
        ("clog", { try $0.clog() }), ("conjugate", { try $0.conjugate() }),
        ("cos", { try $0.cos() }), ("cosh", { try $0.cosh() }), ("csqrt", { try $0.csqrt() }),
        ("exp", { try $0.exp() }), ("expm1", { try $0.expm1() }), ("floor", { try $0.floor() }),
        ("isneginf", { try $0.isneginf() }), ("isposinf", { try $0.isposinf() }),
        ("isnan", { $0.isnan() }), ("isinf", { $0.isinf() }), ("isfinite", { $0.isfinite() }),
        ("log", { try $0.log() }), ("log10", { try $0.log10() }), ("log1p", { try $0.log1p() }),
        ("log2", { try $0.log2() }), ("logicalNot", { try $0.logicalNot() }),
        ("negated", { try $0.negated() }), ("round", { try $0.round() }),
        ("sign", { try $0.sign() }), ("sin", { try $0.sin() }), ("sinh", { try $0.sinh() }),
        ("sqrt", { try $0.sqrt() }), ("square", { try $0.square() }), ("tan", { try $0.tan() }),
        ("tanh", { try $0.tanh() }), ("trunc", { try $0.trunc() }),
        // Reductions
        ("all", { $0.all() }), ("any", { $0.any() }), ("argmax", { try $0.argmax() }),
        ("argmin", { try $0.argmin() }), ("argmaxArray", { try $0.argmaxArray() }),
        ("argminArray", { try $0.argminArray() }), ("argsort", { $0.argsort() }),
        ("complexMean", { try $0.complexMean() }), ("complexProd", { try $0.complexProd() }),
        ("complexSum", { try $0.complexSum() }), ("cumprod", { try $0.cumprod() }),
        ("cumsum", { try $0.cumsum() }), ("max", { try $0.max() }), ("mean", { try $0.mean() }),
        ("median", { try $0.median() }), ("min", { try $0.min() }), ("prod", { try $0.prod() }),
        ("ptp", { try $0.ptp() }), ("std", { try $0.std() }), ("sum", { try $0.sum() }),
        ("variance", { try $0.variance() }),
        // Shape and conversion
        ("T", { $0.T }), ("flatten", { $0.flatten() }), ("squeeze", { $0.squeeze() }),
        ("ravel", { $0.ravel() }), ("copy", { $0.copy() }), ("flip", { try $0.flip() }),
        ("realPart", { $0.realPart() }), ("imagPart", { $0.imagPart() }),
        ("promoteToComplex", { $0.promoteToComplex() }),
        ("toInterleaved", { $0.toInterleaved() as Any }), ("description", { $0.description }),
        ("debugDescription", { $0.debugDescription }), ("strides", { $0.strides }),
        ("zerosLike", { NDArray.zerosLike($0) }), ("onesLike", { NDArray.onesLike($0) }),
        ("concatenate", { try NDArray.concatenate([$0]) }), ("stack", { try NDArray.stack([$0]) }),
        // Fourier transforms
        ("fft", { try NDArray.fft($0) }), ("ifft", { try NDArray.ifft($0) }),
        ("rfft", { try NDArray.rfft($0) }), ("fft2", { try NDArray.fft2($0) }),
        ("ifft2", { try NDArray.ifft2($0) }), ("fftn", { try NDArray.fftn($0) }),
        ("ifftn", { try NDArray.ifftn($0) }),
    ]

    func testFunctionsOfOneArray() throws {
        for a in try arrays() {
            for (name, function) in functions { call(name, [a]) { try function(a) } }
        }
    }

    // MARK: - One array and an integer

    private let integerFunctions: [(String, (NDArray, Int) throws -> Any)] = [
        ("[i]", { try $0[$1] }), ("[complex: i]", { try $0[complex: $1] }),
        ("[i, 0]", { try $0[$1, 0] }), ("[0, i]", { try $0[0, $1] }),
        ("[0, i, -1]", { try $0[0, $1, -1] }), ("[[0, i]]", { try $0[[0, $1]] }),
        ("[[i]]", { try $0[[$1]] }), ("[row:]", { try $0[row: $1] }),
        ("[col:]", { try $0[col: $1] }), ("[indices:]", { try $0[indices: [0, $1]] }),
        ("[complex: i, 0]", { try $0[complex: $1, 0] }),
        ("flatIndex", { try $0.flatIndex([$1]) }), ("getReal", { try $0.getReal(at: $1) }),
        ("getComplex", { try $0.getComplex(at: $1) }),
        ("isNonZero", { try $0.isNonZero(at: $1) }), ("diag", { try NDArray.diag($0, k: $1) }),
        ("reshape", { try $0.reshape([$1]) }), ("reshape 2", { try $0.reshape([$1, -1]) }),
        ("reshape 3", { try $0.reshape([3, $1]) }), ("repeat", { try $0.repeat($1 % 5) }),
        ("tile", { try $0.tile([$1 % 5]) }), ("roll", { try $0.roll($1) }),
        ("split", { try $0.split(indices: [$1]) }), ("diff", { try $0.diff(n: $1) }),
        ("std", { try $0.std(ddof: $1) }), ("variance", { try $0.variance(ddof: $1) }),
        ("squeeze", { try $0.squeeze(axis: $1) }), ("expandDims", { try $0.expandDims(axis: $1) }),
        ("all", { try $0.all(axis: $1) }), ("any", { try $0.any(axis: $1) }),
        ("cumprod", { try $0.cumprod(axis: $1) }), ("cumsum", { try $0.cumsum(axis: $1) }),
        ("max", { try $0.max(axis: $1) }), ("mean", { try $0.mean(axis: $1) }),
        ("min", { try $0.min(axis: $1) }), ("prod", { try $0.prod(axis: $1) }),
        ("ptp", { try $0.ptp(axis: $1) }), ("std axis", { try $0.std(axis: $1) }),
        ("sum", { try $0.sum(axis: $1) }), ("variance axis", { try $0.variance(axis: $1) }),
        ("sum keepdims", { try $0.sum(axis: $1, keepdims: true) }),
        ("argsort", { try $0.argsort(axis: $1) }),
        ("argmin", { try $0.argmin(axis: $1) }), ("argmax", { try $0.argmax(axis: $1) }),
        ("median", { try $0.median(axis: $1) }),
        ("percentile", { try $0.percentile(50, axis: $1) }),
        ("quantile", { try $0.quantile(0.3, axis: $1) }),
        ("argmin keepdims", { try $0.argmin(axis: $1, keepdims: true) }),
        ("median keepdims", { try $0.median(axis: $1, keepdims: true) }),
        ("all keepdims", { try $0.all(axis: $1, keepdims: true) }),
        ("diff axis", { try $0.diff(axis: $1) }), ("flip", { try $0.flip(axis: $1) }),
        ("transpose", { try $0.transpose(axes: [0, $1]) }),
        ("concatenate", { try NDArray.concatenate([$0, $0], axis: $1) }),
        ("stack", { try NDArray.stack([$0, $0], axis: $1) }),
    ]

    func testFunctionsOfAnArrayAndAnInteger() throws {
        for a in try arrays() {
            for i in Self.integers {
                for (name, function) in integerFunctions {
                    call("\(name) \(i)", [a]) { try function(a, i) }
                }
            }
        }
    }

    func testFunctionsOfAnArrayAndTwoIntegers() throws {
        let functions: [(String, (NDArray, Int, Int) throws -> Any)] = [
            ("swapaxes", { try $0.swapaxes($1, $2) }),
            ("moveaxis", { try $0.moveaxis(source: $1, destination: $2) }),
            ("[a..<b]", { $0[Swift.min($1, $2)..<Swift.max($1, $2)] }),
            ("[a..<b, 1..<3]", { try $0[Swift.min($1, $2)..<Swift.max($1, $2), 1..<3] }),
            ("[1..<3, a..<b]", { try $0[1..<3, Swift.min($1, $2)..<Swift.max($1, $2)] }),
            ("split", { try $0.split(indices: [$1, 1], axis: $2) }),
            ("repeat", { try $0.repeat($1 % 5, axis: $2) }), ("tile", { try $0.tile([$1 % 5, $2 % 5]) }),
            ("roll", { try $0.roll($1, axis: $2) }), ("diff", { try $0.diff(n: $1, axis: $2) }),
            ("std", { try $0.std(axis: $2, ddof: $1) }),
        ]
        for a in try arrays() {
            for i in Self.integers {
                for axis in Self.axes {
                    for (name, function) in functions {
                        call("\(name) \(i) \(axis)", [a]) { try function(a, i, axis) }
                    }
                }
            }
        }
    }

    // MARK: - One array and a number

    private let numberFunctions: [(String, (NDArray, Double) throws -> Any)] = [
        ("a + s", { try $0 + $1 }), ("a - s", { try $0 - $1 }), ("a * s", { try $0 * $1 }),
        ("a / s", { try $0 / $1 }), ("s + a", { try $1 + $0 }), ("s - a", { try $1 - $0 }),
        ("s * a", { try $1 * $0 }), ("s / a", { try $1 / $0 }), ("power", { try $0.power($1) }),
        ("scalarDivide", { try $0.scalarDivide($1) }), ("equal", { try $0.equal($1) }),
        ("notEqual", { try $0.notEqual($1) }), ("less", { try $0.less($1) }),
        ("lessEqual", { try $0.lessEqual($1) }), ("greater", { try $0.greater($1) }),
        ("greaterEqual", { try $0.greaterEqual($1) }), ("addInterval", { try $0.addInterval($1) }),
        ("clip", { try $0.clip(min: $1, max: 1) }), ("clip max", { try $0.clip(min: 0, max: $1) }),
        ("percentile", { try $0.percentile($1) }), ("quantile", { try $0.quantile($1) }),
        ("fullLike", { NDArray.fullLike($0, value: $1) }),
        ("full", { try NDArray.full($0.shape, value: $1, dtype: $0.dtype) }),
        ("set", { var a = $0; try a.set($1, at: 0); return a }),
        ("setReal", { var a = $0; try a.setReal(at: -1, value: $1); return a }),
        ("setComplex", { var a = $0; try a.setComplex(at: -1, re: $1, im: $1); return a }),
        ("maskSet", { var a = $0; try a.maskSet($0, value: $1); return a }),
        ("booleanSet", { var a = $0; try a.booleanSet($0, to: $1); return a }),
        ("+=", { var a = $0; try a += $1; return a }), ("-=", { var a = $0; try a -= $1; return a }),
        ("*=", { var a = $0; try a *= $1; return a }), ("/=", { var a = $0; try a /= $1; return a }),
    ]

    func testFunctionsOfAnArrayAndANumber() throws {
        for a in try arrays() {
            for s in Self.numbers {
                for (name, function) in numberFunctions {
                    call("\(name) \(s)", [a]) { try function(a, s) }
                }
            }
        }
    }

    // MARK: - Two arrays

    private let binaryFunctions: [(String, (NDArray, NDArray) throws -> Any)] = [
        ("+", { try $0 + $1 }), ("-", { try $0 - $1 }), ("*", { try $0 * $1 }),
        ("/", { try $0 / $1 }), ("+=", { var a = $0; try a += $1; return a }),
        ("-=", { var a = $0; try a -= $1; return a }), ("*=", { var a = $0; try a *= $1; return a }),
        ("/=", { var a = $0; try a /= $1; return a }), ("==", { $0 == $1 }),
        ("addArray", { try $0.addArray($1) }), ("subtractDates", { try $0.subtractDates($1) }),
        ("arctan2", { try $0.arctan2($1) }), ("floorDivide", { try $0.floorDivide($1) }),
        ("floorMod", { try $0.floorMod($1) }), ("mod", { try $0.mod($1) }),
        ("power", { try $0.power($1) }), ("equal", { try $0.equal($1) }),
        ("notEqual", { try $0.notEqual($1) }), ("less", { try $0.less($1) }),
        ("lessEqual", { try $0.lessEqual($1) }), ("greater", { try $0.greater($1) }),
        ("greaterEqual", { try $0.greaterEqual($1) }), ("logicalAnd", { try $0.logicalAnd($1) }),
        ("logicalOr", { try $0.logicalOr($1) }), ("logicalXor", { try $0.logicalXor($1) }),
        ("allclose", { try NDArray.allclose($0, $1) }), ("dot", { try $0.dot($1) }),
        ("inner", { try $0.inner($1) }), ("outer", { try $0.outer($1) }),
        ("matmul", { try $0.matmul($1) }), ("cross", { try $0.cross($1) }),
        ("where", { try NDArray.where($0, $1, $1) }), ("where x", { try NDArray.where($1, $0, $1) }),
        ("[mask:]", { try $0[mask: $1] }), ("[ndIndices:]", { try $0[ndIndices: $1] }),
        ("booleanIndex", { try $0.booleanIndex($1) }),
        ("booleanSet", { var a = $0; try a.booleanSet($1, to: 1); return a }),
        ("booleanSetInt64", { var a = $0; try a.booleanSetInt64($1, to: 1); return a }),
        ("concatenate", { try NDArray.concatenate([$0, $1], axis: -1) }),
        ("stack", { try NDArray.stack([$0, $1], axis: 1) }),
        ("fromPolar", { try NDArray.fromPolar(magnitude: $0, phase: $1) }),
        ("complexArray", { try NDArray.complexArray(real: $0, imag: $1) }),
        ("meshgrid", { try NDArray.meshgrid(x: $0, y: $1) }),
        ("intersect1d", { try NDArray.intersect1d($0, $1) }),
        ("union1d", { try NDArray.union1d($0, $1) }),
        ("setdiff1d", { try NDArray.setdiff1d($0, $1) }),
        ("setxor1d", { try NDArray.setxor1d($0, $1) }), ("in1d", { try NDArray.in1d($0, $1) }),
    ]

    func testFunctionsOfTwoArrays() throws {
        let arrays = try arrays(
            of: [[], [0], [1], [3], [0, 3], [1, 3], [2, 3], [3, 3], [2, 0, 3], [1, 2, 3]])
        for a in arrays {
            for b in arrays {
                for (name, function) in binaryFunctions { call(name, [a, b]) { try function(a, b) } }
            }
        }
    }

    // MARK: - Creation

    func testCreation() throws {
        for dtype in ArrayDType.allCases {
            for i in Self.integers where i < 1 << 40 {
                for shape in [[i], [i, 2], [0, i], [i, i, i]] {
                    call("zeros \(shape)") { try NDArray.zeros(shape, dtype: dtype) }
                    call("ones \(shape)") { try NDArray.ones(shape, dtype: dtype) }
                    call("init \(shape)") { try NDArray(shape: shape, data: [1, 2]) }
                    call("random \(shape)") { try NDArray.random(shape) }
                    call("randn \(shape)") { try NDArray.randn(shape) }
                    call("randint \(shape)") { try NDArray.randint(low: .min, high: .max, shape: shape) }
                }
                call("eye \(i)") { try NDArray.eye(i, dtype: dtype) }
            }
        }
        for i in Self.integers {
            call("linspace \(i)") { try NDArray.linspace(start: 0, stop: 1, num: i % 9) }
            call("fftfreq \(i)") { try NDArray.fftfreq(i % 9) }
            for j in Self.integers {
                call("randint \(i) \(j)") { try NDArray.randint(low: i, high: j, shape: [2]) }
            }
        }
        for start in Self.numbers {
            for stop in Self.numbers {
                for num in [-1, 0, 1, 2, 5] {
                    let name = "\(start) \(stop) \(num)"
                    call("linspace \(name)") { try NDArray.linspace(start: start, stop: stop, num: num) }
                    call("logspace \(name)") { try NDArray.logspace(start: start, stop: stop, num: num) }
                    call("geomspace \(name)") {
                        try NDArray.geomspace(start: start, stop: stop, num: num)
                    }
                }
                for step in Self.numbers where !(abs(stop - start) / abs(step) > 1e4) {
                    call("arange \(start) \(stop) \(step)") {
                        try NDArray.arange(start: start, stop: stop, step: step)
                    }
                }
            }
        }
    }

    /// Call `body`, which may only fail with an error of the library.
    private func call(_ name: String, _ arrays: [NDArray] = [], _ body: () throws -> Any) {
        do {
            let result = try body()
            // Every array that comes back must have as many elements as its shape says.
            if let array = result as? NDArray, array.size != array.shape.reduce(1, *) {
                XCTFail("\(name) \(arrays.map(\.shape)): shape \(array.shape), size \(array.size)")
            }
        } catch {
            if !(error is NDArrayError) { XCTFail("\(name): \(error)") }
        }
    }
}
