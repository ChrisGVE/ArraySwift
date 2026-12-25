//
//  NDArrayReductionTests.swift
//  ArraySwiftTests
//
//  Reductions along each axis, with and without keepdims, for real, complex, int64
//  and bool arrays. Expected values come from NumPy 2.5.5.
//

import XCTest
@testable import ArraySwift

final class NDArrayReductionTests: XCTestCase {

    private typealias AxisFunction = (NDArray, Int) throws -> NDArray

    // MARK: - Along an axis

    func testReductionsAlongEveryAxis() throws {
        let a = try NDArray(shape: [2, 2, 3], data: [3, -1, 4, 1, -5, 9, 2, 6, -5, 3, 5, -8])
        // a.<name>(axis=0), with ddof=1 where the name says so
        try checkReductions(of: a, axis: 0, [
            ("prod", { try $0.prod(axis: $1) }, { try $0.prod(axis: $1, keepdims: true) }, [6.0, -6.0, -20.0, 3.0, -25.0, -72.0]),
            ("mean", { try $0.mean(axis: $1) }, { try $0.mean(axis: $1, keepdims: true) }, [2.5, 2.5, -0.5, 2.0, 0.0, 0.5]),
            ("sum", { try $0.sum(axis: $1) }, { try $0.sum(axis: $1, keepdims: true) }, [5.0, 5.0, -1.0, 4.0, 0.0, 1.0]),
            ("min", { try $0.min(axis: $1) }, { try $0.min(axis: $1, keepdims: true) }, [2.0, -1.0, -5.0, 1.0, -5.0, -8.0]),
            ("max", { try $0.max(axis: $1) }, { try $0.max(axis: $1, keepdims: true) }, [3.0, 6.0, 4.0, 3.0, 5.0, 9.0]),
            ("std", { try $0.std(axis: $1) }, { try $0.std(axis: $1, keepdims: true) }, [0.5, 3.5, 4.5, 1.0, 5.0, 8.5]),
            ("variance", { try $0.variance(axis: $1) }, { try $0.variance(axis: $1, keepdims: true) }, [0.25, 12.25, 20.25, 1.0, 25.0, 72.25]),
            ("std ddof 1", { try $0.std(axis: $1, ddof: 1) }, { try $0.std(axis: $1, ddof: 1, keepdims: true) }, [0.7071067811865476, 4.949747468305833, 6.363961030678928, 1.4142135623730951, 7.0710678118654755, 12.020815280171307]),
            ("variance ddof 1", { try $0.variance(axis: $1, ddof: 1) }, { try $0.variance(axis: $1, ddof: 1, keepdims: true) }, [0.5, 24.5, 40.5, 2.0, 50.0, 144.5]),
        ])
        // a.<name>(axis=1), with ddof=1 where the name says so
        try checkReductions(of: a, axis: 1, [
            ("prod", { try $0.prod(axis: $1) }, { try $0.prod(axis: $1, keepdims: true) }, [3.0, 5.0, 36.0, 6.0, 30.0, 40.0]),
            ("mean", { try $0.mean(axis: $1) }, { try $0.mean(axis: $1, keepdims: true) }, [2.0, -3.0, 6.5, 2.5, 5.5, -6.5]),
            ("sum", { try $0.sum(axis: $1) }, { try $0.sum(axis: $1, keepdims: true) }, [4.0, -6.0, 13.0, 5.0, 11.0, -13.0]),
            ("min", { try $0.min(axis: $1) }, { try $0.min(axis: $1, keepdims: true) }, [1.0, -5.0, 4.0, 2.0, 5.0, -8.0]),
            ("max", { try $0.max(axis: $1) }, { try $0.max(axis: $1, keepdims: true) }, [3.0, -1.0, 9.0, 3.0, 6.0, -5.0]),
            ("std", { try $0.std(axis: $1) }, { try $0.std(axis: $1, keepdims: true) }, [1.0, 2.0, 2.5, 0.5, 0.5, 1.5]),
            ("variance", { try $0.variance(axis: $1) }, { try $0.variance(axis: $1, keepdims: true) }, [1.0, 4.0, 6.25, 0.25, 0.25, 2.25]),
            ("std ddof 1", { try $0.std(axis: $1, ddof: 1) }, { try $0.std(axis: $1, ddof: 1, keepdims: true) }, [1.4142135623730951, 2.8284271247461903, 3.5355339059327378, 0.7071067811865476, 0.7071067811865476, 2.1213203435596424]),
            ("variance ddof 1", { try $0.variance(axis: $1, ddof: 1) }, { try $0.variance(axis: $1, ddof: 1, keepdims: true) }, [2.0, 8.0, 12.5, 0.5, 0.5, 4.5]),
        ])
        // a.<name>(axis=2), with ddof=1 where the name says so
        try checkReductions(of: a, axis: 2, [
            ("prod", { try $0.prod(axis: $1) }, { try $0.prod(axis: $1, keepdims: true) }, [-12.0, -45.0, -60.0, -120.0]),
            ("mean", { try $0.mean(axis: $1) }, { try $0.mean(axis: $1, keepdims: true) }, [2.0, 1.6666666666666667, 1.0, 0.0]),
            ("sum", { try $0.sum(axis: $1) }, { try $0.sum(axis: $1, keepdims: true) }, [6.0, 5.0, 3.0, 0.0]),
            ("min", { try $0.min(axis: $1) }, { try $0.min(axis: $1, keepdims: true) }, [-1.0, -5.0, -5.0, -8.0]),
            ("max", { try $0.max(axis: $1) }, { try $0.max(axis: $1, keepdims: true) }, [4.0, 9.0, 6.0, 5.0]),
            ("std", { try $0.std(axis: $1) }, { try $0.std(axis: $1, keepdims: true) }, [2.160246899469287, 5.734883511361751, 4.546060565661952, 5.715476066494082]),
            ("variance", { try $0.variance(axis: $1) }, { try $0.variance(axis: $1, keepdims: true) }, [4.666666666666667, 32.888888888888886, 20.666666666666668, 32.666666666666664]),
            ("std ddof 1", { try $0.std(axis: $1, ddof: 1) }, { try $0.std(axis: $1, ddof: 1, keepdims: true) }, [2.6457513110645907, 7.023769168568492, 5.5677643628300215, 7.0]),
            ("variance ddof 1", { try $0.variance(axis: $1, ddof: 1) }, { try $0.variance(axis: $1, ddof: 1, keepdims: true) }, [7.0, 49.33333333333333, 31.0, 49.0]),
        ])
    }

    func testPtpAlongEveryAxis() throws {
        let a = try NDArray(shape: [2, 2, 3], data: [3, -1, 4, 1, -5, 9, 2, 6, -5, 3, 5, -8])
        // numpy.ptp(a, axis=0), axis=1 and axis=2, then numpy.ptp(a)
        try XCTAssertEqual(a.ptp(axis: 0).real, [1.0, 7.0, 9.0, 2.0, 10.0, 17.0])
        try XCTAssertEqual(a.ptp(axis: 1).real, [2.0, 4.0, 5.0, 1.0, 1.0, 3.0])
        try XCTAssertEqual(a.ptp(axis: -1).real, [5.0, 14.0, 11.0, 13.0])
        try XCTAssertEqual(a.ptp(axis: 0).shape, [2, 3])
        try XCTAssertEqual(a.ptp().item(), 17.0)
    }

    func testAllAndAnyAlongAnAxis() throws {
        let a = try NDArray([[0, 1, 2], [0, 0, 3], [4, 5, 6]])
        // a.all(axis=0), a.all(axis=1)
        try XCTAssertEqual(a.all(axis: 0).real, [0, 0, 1])
        try XCTAssertEqual(a.all(axis: 1).real, [0, 0, 1])
        let b = try NDArray([[0, 1, 0], [0, 0, 0]])
        // b.any(axis=0), b.any(axis=1)
        try XCTAssertEqual(b.any(axis: 0).real, [0, 1, 0])
        try XCTAssertEqual(b.any(axis: -1).real, [1, 0])
    }

    func testComplexReductionsAlongEveryAxis() throws {
        let c = try NDArray.complexArray(
            shape: [2, 3], real: [1, -3, 2, -0.5, 0, 4], imag: [2, 0.5, 0, -1.5, 1, -1])
        // c.<name>(axis=0)
        for (name, result, re, im) in try [
            ("sum", c.sum(axis: 0), [0.5, -3.0, 6.0], [0.5, 1.5, -1.0]),
            ("prod", c.prod(axis: 0), [2.5, -0.5, 8.0], [-2.5, -3.0, -2.0]),
            ("mean", c.mean(axis: 0), [0.25, -1.5, 3.0], [0.25, 0.75, -0.5]),
            ("cumsum", c.cumsum(axis: 0), [1.0, -3.0, 2.0, 0.5, -3.0, 6.0], [2.0, 0.5, 0.0, 0.5, 1.5, -1.0]),
            ("cumprod", c.cumprod(axis: 0), [1.0, -3.0, 2.0, 2.5, -0.5, 8.0], [2.0, 0.5, 0.0, -2.5, -3.0, -2.0]),
            ("diff", c.diff(axis: 0), [-1.5, 3.0, 2.0], [-3.5, 0.5, -1.0]),
        ] {
            assertClose(result.real, re, "\(name) on axis 0")
            assertClose(result.imag!, im, "\(name) on axis 0")
        }
        try assertClose(c.variance(axis: 0).real, [3.625, 2.3125, 1.25], "variance")
        try assertClose(c.std(axis: 0).real, [1.9039432764659772, 1.5206906325745548, 1.118033988749895], "std")
        // c.<name>(axis=1)
        for (name, result, re, im) in try [
            ("sum", c.sum(axis: 1), [0.0, 3.5], [2.5, -1.5]),
            ("prod", c.prod(axis: 1), [-8.0, 5.5], [-11.0, -3.5]),
            ("mean", c.mean(axis: 1), [0.0, 1.1666666666666665], [0.8333333333333333, -0.5]),
            ("cumsum", c.cumsum(axis: 1), [1.0, -2.0, 0.0, -0.5, -0.5, 3.5], [2.0, 2.5, 2.5, -1.5, -0.5, -1.5]),
            ("cumprod", c.cumprod(axis: 1), [1.0, -4.0, -8.0, -0.5, 1.5, 5.5], [2.0, -5.5, -11.0, -1.5, -0.5, -3.5]),
            ("diff", c.diff(axis: 1), [-4.0, 5.0, 0.5, 4.0], [-1.5, -0.5, 2.5, -2.0]),
        ] {
            assertClose(result.real, re, "\(name) on axis 1")
            assertClose(result.imag!, im, "\(name) on axis 1")
        }
        try assertClose(c.variance(axis: 1).real, [5.388888888888888, 5.222222222222222], "variance")
        try assertClose(c.std(axis: 1).real, [2.321398046197353, 2.2852182001336816], "std")
        // c.var(), c.std(ddof=1), c.prod(), c.mean()
        try XCTAssertEqual(c.variance(), 6.090277777777778, accuracy: 1e-14)
        try XCTAssertEqual(c.std(ddof: 1), 2.7033929298815096, accuracy: 1e-14)
        try XCTAssertEqual(c.complexProd().real, -82.5, accuracy: 1e-12)
        try XCTAssertEqual(c.complexProd().imag, -32.5, accuracy: 1e-12)
        try XCTAssertEqual(c.complexMean().real, 0.5833333333333333, accuracy: 1e-15)
        try XCTAssertEqual(c.complexMean().imag, 0.16666666666666666, accuracy: 1e-15)
        try XCTAssertEqual(c.sum(axis: 1, keepdims: true).shape, [2, 1])
        try XCTAssertEqual(c.sum(axis: 1, keepdims: true).dtype, .complex128)
    }

    /// Reducing the only axis leaves one element, which keepdims must not wrap twice.
    func testKeepdimsOfOneDimensionalArray() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        // numpy.arange(1.0, 4).sum(axis=0, keepdims=True).shape == (1,)
        try XCTAssertEqual(a.sum(axis: 0, keepdims: true).shape, [1])
        try XCTAssertEqual(a.std(axis: -1, keepdims: true).shape, [1])
        try XCTAssertEqual(a.max(axis: 0, keepdims: true).real, [3])
        try XCTAssertEqual(NDArray([[1.0, 2.0]]).sum(axis: 1, keepdims: true).shape, [1, 1])
    }

    func testQuantile() throws {
        let a = NDArray([4.0, 1, 3, 2, 10])
        // numpy.quantile([4, 1, 3, 2, 10], [0, 0.25, 0.3, 0.5, 1])
        try assertClose(
            [0, 0.25, 0.3, 0.5, 1].map { try a.quantile($0).item() }, [1, 2, 2.2, 3, 10], "quantile")
        // numpy.percentile([4, 1, 3, 2, 10], [0, 100])
        try XCTAssertEqual(a.percentile(0).item(), 1)
        try XCTAssertEqual(a.percentile(100).item(), 10)
        try XCTAssertEqual(quantile(a, 0.5).item(), a.median().item())
    }

    // MARK: - NaN

    func testExtremaPropagateNaN() throws {
        // a = numpy.array([[1, nan, 0], [3, 2, 5]]); a.min(axis=1), a.max(axis=1),
        // a.max(axis=0), numpy.ptp(a, axis=1)
        let a = try NDArray([[1, .nan, 0], [3, 2, 5]])
        try assertClose(a.min(axis: 1).real, [.nan, 2], "min")
        try assertClose(a.max(axis: 1).real, [.nan, 5], "max")
        try assertClose(a.max(axis: 0).real, [3, .nan, 5], "max")
        try assertClose(a.ptp(axis: 1).real, [.nan, 3], "ptp")
        for data in [[Double.nan, 1, 2], [1, .nan, 2], [1, 2, .nan]] {
            // numpy.min(data), numpy.max(data), numpy.ptp(data)
            try XCTAssertTrue(NDArray(data).min().item().isNaN, "min of \(data)")
            try XCTAssertTrue(NDArray(data).max().item().isNaN, "max of \(data)")
            try XCTAssertTrue(NDArray(data).ptp().item().isNaN, "ptp of \(data)")
            // numpy.argmin(data), numpy.argmax(data): the position of the first NaN
            try XCTAssertEqual(NDArray(data).argmin(), data.firstIndex { $0.isNaN })
            try XCTAssertEqual(NDArray(data).argmax(), data.firstIndex { $0.isNaN })
        }
    }

    /// Opposite infinities add up to NaN, but are ordinary values for an order.
    func testExtremaWithOppositeInfinities() throws {
        let a = NDArray([2, .infinity, 1, -.infinity, 3])
        // a = numpy.array([2, inf, 1, -inf, 3]); a.min(), a.max(), a.argmin(), a.argmax(), median
        try XCTAssertEqual(a.min().item(), -.infinity)
        try XCTAssertEqual(a.max().item(), .infinity)
        try XCTAssertEqual(a.argmin(), 3)
        try XCTAssertEqual(a.argmax(), 1)
        try XCTAssertEqual(a.median().item(), 2)
    }

    // MARK: - int64 and bool input

    /// An int64 or bool array gives, bit for bit, what its values give as float64. Only a
    /// zero can differ, which has no sign among whole numbers.
    func testReductionsOfIntegersMatchFloat64() throws {
        let shape = [3, 4, 5]
        let values = (0..<60).map { Int64(($0 * 37) % 23 - 11) }
        let sources = try [
            NDArray(shape: shape, int64Data: values),
            NDArray(shape: shape, boolData: values.map { $0 > 0 }),
        ]
        let scalars: [(String, (NDArray) throws -> Double)] = [
            ("sum", { try $0.sum().item() }), ("prod", { try $0.prod().item() }),
            ("mean", { try $0.mean().item() }),
            ("variance", { try $0.variance() }), ("std", { try $0.std(ddof: 1) }),
            ("min", { try $0.min().item() }), ("max", { try $0.max().item() }),
            ("ptp", { try $0.ptp().item() }),
            ("argmin", { try Double($0.argmin()) }), ("argmax", { try Double($0.argmax()) }),
            ("median", { try $0.median().item() }),
            ("percentile", { try $0.percentile(33).item() }),
            ("all", { $0.all() ? 1 : 0 }), ("any", { $0.any() ? 1 : 0 }),
            ("complexProd", { try $0.complexProd().real }),
        ]
        let arrays: [(String, AxisFunction)] = [
            ("sum", { try $0.sum(axis: $1) }), ("prod", { try $0.prod(axis: $1) }),
            ("mean", { try $0.mean(axis: $1) }), ("variance", { try $0.variance(axis: $1) }),
            ("std", { try $0.std(axis: $1, ddof: 1) }), ("min", { try $0.min(axis: $1) }),
            ("max", { try $0.max(axis: $1) }), ("ptp", { try $0.ptp(axis: $1) }),
            ("all", { try $0.all(axis: $1) }), ("any", { try $0.any(axis: $1) }),
            ("cumsum", { try $0.cumsum(axis: $1) }), ("cumprod", { try $0.cumprod(axis: $1) }),
            ("diff", { try $0.diff(axis: $1) }), ("flat cumsum", { a, _ in try a.cumsum() }),
            ("flat cumprod", { a, _ in try a.cumprod() }), ("flat diff", { a, _ in try a.diff(n: 2) }),
        ]
        // Truth values have no distances, and `diff` tells whether they are not equal.
        let needDistances = ["ptp", "percentile", "diff", "flat diff"]
        for a in sources {
            let float = try NDArray(shape: shape, data: a.real)
            for (name, function) in scalars where a.dtype != .bool || !needDistances.contains(name) {
                try XCTAssertEqual(
                    (function(a) + 0).bitPattern, (function(float) + 0).bitPattern,
                    "\(name) of \(a.dtype)")
            }
            for (name, function) in arrays where a.dtype != .bool || !needDistances.contains(name) {
                for axis in 0..<3 {
                    let (got, want) = try (function(a, axis), function(float, axis))
                    XCTAssertEqual(got.shape, want.shape, "\(name) of \(a.dtype) on \(axis)")
                    XCTAssertEqual(
                        got.real.map { ($0 + 0).bitPattern }, want.real.map { ($0 + 0).bitPattern },
                        "\(name) of \(a.dtype) on \(axis)")
                }
            }
            try XCTAssertTrue(NDArray.allclose(a, float, rtol: 0, atol: 0))
        }
    }

    // MARK: - Helpers

    /// Compare each reduction with the expected values, for the axis counted from
    /// either end, and check the shape with and without keepdims.
    private func checkReductions(
        of a: NDArray, axis: Int, _ cases: [(String, AxisFunction, AxisFunction, [Double])],
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        var reduced = a.shape
        reduced.remove(at: axis)
        var kept = a.shape
        kept[axis] = 1
        for (name, function, keepingDims, want) in cases {
            for axis in [axis, axis - a.ndim] {
                let message = "\(name) on axis \(axis)"
                let result = try function(a, axis)
                XCTAssertEqual(result.shape, reduced, message, file: file, line: line)
                assertClose(result.real, want, message, file: file, line: line)
                let wide = try keepingDims(a, axis)
                XCTAssertEqual(wide.shape, kept, message, file: file, line: line)
                XCTAssertEqual(wide.real, result.real, message, file: file, line: line)
            }
        }
    }

    private func assertClose(
        _ actual: [Double], _ want: [Double], _ message: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, want.count, message, file: file, line: line)
        for (x, y) in zip(actual, want) {
            if y.isNaN {
                XCTAssertTrue(x.isNaN, "\(message): \(x)", file: file, line: line)
            } else {
                XCTAssertEqual(x, y, accuracy: 1e-13 * max(1, abs(y)), message, file: file, line: line)
            }
        }
    }
}
