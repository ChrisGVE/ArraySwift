//
//  NDArrayMathTests.swift
//  ArraySwiftTests
//
//  Values of the element-wise math functions, taken from NumPy 2.5.5: real and
//  complex input, the edges of each domain, and the branch cuts.
//

import XCTest
@testable import ArraySwift

final class NDArrayMathTests: XCTestCase {

    private typealias Function = (NDArray) throws -> NDArray

    // MARK: - Real input

    func testRealFunctions() throws {
        let x = NDArray([0.1, 0.5, 1.0])
        // numpy.<name>([0.1, 0.5, 1.0])
        let cases: [(String, Function, [Double])] = [
            ("abs", { try $0.abs() }, [0.1, 0.5, 1.0]),
            ("sqrt", { try $0.sqrt() }, [0.31622776601683794, 0.7071067811865476, 1.0]),
            ("square", { try $0.square() }, [0.010000000000000002, 0.25, 1.0]),
            ("sign", { try $0.sign() }, [1.0, 1.0, 1.0]),
            ("exp", { try $0.exp() }, [1.1051709180756477, 1.6487212707001282, 2.718281828459045]),
            ("log", { try $0.log() }, [-2.3025850929940455, -0.6931471805599453, 0.0]),
            ("log2", { try $0.log2() }, [-3.321928094887362, -1.0, 0.0]),
            ("log10", { try $0.log10() }, [-1.0, -0.3010299956639812, 0.0]),
            ("log1p", { try $0.log1p() }, [0.09531017980432487, 0.4054651081081644, 0.6931471805599453]),
            ("expm1", { try $0.expm1() }, [0.10517091807564763, 0.6487212707001282, 1.7182818284590453]),
            ("sin", { try $0.sin() }, [0.09983341664682815, 0.479425538604203, 0.8414709848078965]),
            ("cos", { try $0.cos() }, [0.9950041652780258, 0.8775825618903728, 0.5403023058681398]),
            ("tan", { try $0.tan() }, [0.10033467208545054, 0.5463024898437905, 1.557407724654902]),
            ("arcsin", { try $0.arcsin() }, [0.1001674211615598, 0.5235987755982988, 1.5707963267948966]),
            ("arccos", { try $0.arccos() }, [1.4706289056333368, 1.0471975511965976, 0.0]),
            ("arctan", { try $0.arctan() }, [0.09966865249116204, 0.46364760900080615, 0.7853981633974483]),
            ("sinh", { try $0.sinh() }, [0.10016675001984403, 0.5210953054937474, 1.1752011936438014]),
            ("cosh", { try $0.cosh() }, [1.0050041680558035, 1.1276259652063807, 1.5430806348152437]),
            ("tanh", { try $0.tanh() }, [0.09966799462495582, 0.46211715726000974, 0.7615941559557649]),
            ("arcsinh", { try $0.arcsinh() }, [0.09983407889920758, 0.48121182505960347, 0.881373587019543]),
            ("arctanh", { try $0.arctanh() }, [0.1003353477310756, 0.5493061443340549, .infinity]),
        ]
        for (name, function, want) in cases {
            try assertClose(function(x), want, name)
        }
        // numpy.arccosh([1, 1.5, 10])
        try assertClose(
            NDArray([1.0, 1.5, 10]).arccosh(), [0.0, 0.9624236501192069, 2.993222846126381], "arccosh")
    }

    func testArctan2Quadrants() throws {
        let y = NDArray([1.0, 1, -1, -1, 0, 0])
        let x = NDArray([1.0, -1, -1, 1, -1, 1])
        // numpy.arctan2([1, 1, -1, -1, 0, 0], [1, -1, -1, 1, -1, 1])
        try assertClose(
            y.arctan2(x),
            [0.7853981633974483, 2.356194490192345, -2.356194490192345, -0.7853981633974483, 3.141592653589793, 0.0],
            "arctan2")
    }

    func testDomainBoundaries() throws {
        let inf = Double.infinity
        let cases: [(String, Function, [Double], [Double])] = [
            // numpy.<name>(input)
            ("log", { try $0.log() }, [0, -1, inf], [-inf, .nan, inf]),
            ("log2", { try $0.log2() }, [0, -1], [-inf, .nan]),
            ("log10", { try $0.log10() }, [0, -1], [-inf, .nan]),
            ("log1p", { try $0.log1p() }, [-1, -2], [-inf, .nan]),
            ("sqrt", { try $0.sqrt() }, [-4, 0, inf], [.nan, 0, inf]),
            ("arcsin", { try $0.arcsin() }, [2, -1], [.nan, -.pi / 2]),
            ("arccos", { try $0.arccos() }, [2, -1], [.nan, .pi]),
            ("arctanh", { try $0.arctanh() }, [1, -1, 2], [inf, -inf, .nan]),
            ("arccosh", { try $0.arccosh() }, [1, 0.5], [0, .nan]),
            ("exp", { try $0.exp() }, [710, -inf], [inf, 0]),
            ("expm1", { try $0.expm1() }, [-inf], [-1]),
            ("arctan", { try $0.arctan() }, [inf, -inf], [.pi / 2, -.pi / 2]),
            ("tanh", { try $0.tanh() }, [inf, -inf], [1, -1]),
        ]
        for (name, function, input, want) in cases {
            try assertClose(function(NDArray(input)), want, name)
        }
        // numpy.emath.sqrt(-4) is 2j; csqrt gives the complex answer on request.
        let root = try NDArray([-4.0]).csqrt()
        XCTAssertEqual(root.real[0], 0, accuracy: 1e-15)
        XCTAssertEqual(root.imag![0], 2, accuracy: 1e-15)
    }

    func testAngle() throws {
        // numpy.angle([1, 0.0, -0.0, -1, numpy.inf, -numpy.inf, numpy.nan])
        try assertClose(
            NDArray([1, 0, -0.0, -1, .infinity, -.infinity, .nan]).angle(),
            [0, 0, .pi, .pi, 0, .pi, .nan], "angle of real values")
        // numpy.angle([1+2j, -3+0.5j, -0.5-1.5j])
        try assertClose(points.angle(), [1.1071487177940904, 2.976443976175166, -1.892546881191539], "angle")
        // numpy.angle([0j, complex(-1, 0), complex(-1, -0.0)])
        try assertClose(
            NDArray.complexArray(shape: [3], real: [0, -1, -1], imag: [0, 0, -0.0]).angle(),
            [0, .pi, -.pi], "angle on the cut")
    }

    /// An int64 or bool array gives, bit for bit, what its values give as float64.
    func testFunctionsOfIntegersMatchFloat64() throws {
        let functions: [(String, Function)] = [
            ("abs", { try $0.abs() }), ("sqrt", { try $0.sqrt() }), ("square", { try $0.square() }),
            ("sign", { try $0.sign() }), ("exp", { try $0.exp() }), ("log", { try $0.log() }),
            ("log2", { try $0.log2() }), ("log10", { try $0.log10() }), ("log1p", { try $0.log1p() }),
            ("expm1", { try $0.expm1() }), ("sin", { try $0.sin() }), ("cos", { try $0.cos() }),
            ("tan", { try $0.tan() }), ("arcsin", { try $0.arcsin() }), ("arccos", { try $0.arccos() }),
            ("arctan", { try $0.arctan() }), ("sinh", { try $0.sinh() }), ("cosh", { try $0.cosh() }),
            ("tanh", { try $0.tanh() }), ("arcsinh", { try $0.arcsinh() }), ("arccosh", { try $0.arccosh() }),
            ("arctanh", { try $0.arctanh() }), ("floor", { try $0.floor() }), ("ceil", { try $0.ceil() }),
            ("round", { try $0.round() }), ("trunc", { try $0.trunc() }), ("angle", { try $0.angle() }),
            ("csqrt", { try $0.csqrt() }), ("clog", { try $0.clog() }), ("realPart", { $0.realPart() }),
            ("imagPart", { $0.imagPart() }),
            ("clip", { try $0.clip(min: -1, max: 2) }), ("arctan2", { try $0.arctan2(NDArray([2.0])) }),
        ]
        let values: [Int64] = [-3, -1, 0, 1, 2, 7, 1 << 40]
        for a in try [
            NDArray(shape: [7], int64Data: values), NDArray(shape: [7], boolData: values.map { $0 > 0 }),
        ] {
            let float = NDArray(a.real)
            // Truth values have no sign.
            for (name, function) in functions where a.dtype != .bool || name != "sign" {
                let (got, want) = try (function(a), function(float))
                XCTAssertEqual(got.dtype, want.dtype, "\(name) of \(a.dtype)")
                XCTAssertEqual(
                    got.real.map { $0.bitPattern }, want.real.map { $0.bitPattern },
                    "\(name) of \(a.dtype)")
                XCTAssertEqual(
                    got.imag?.map { $0.bitPattern }, want.imag?.map { $0.bitPattern },
                    "\(name) of \(a.dtype)")
            }
        }
    }

    // MARK: - Complex input

    /// One point in the first, one in the second, and one in the third quadrant.
    private let points = try! NDArray.complexArray(shape: [3], real: [1, -3, -0.5], imag: [2, 0.5, -1.5])

    func testComplexFunctions() throws {
        // numpy.<name>([1+2j, -3+0.5j, -0.5-1.5j])
        let cases: [(String, Function, [Double], [Double])] = [
            (
                "square", { try $0.square() },
                [-3.0, 8.75, -2.0],
                [4.0, -3.0, 1.5]
            ),
            (
                "sqrt", { try $0.sqrt() },
                [1.272019649514069, 0.14384238796180673, 0.7352342586156433],
                [0.7861513777574233, 1.738013415533538, -1.0200830432087846]
            ),
            (
                "exp", { try $0.exp() },
                [-1.1312043837568135, 0.04369226300728118, 0.04290428159373744],
                [2.4717266720048188, 0.02386919206778745, -0.6050112922850016]
            ),
            (
                "log", { try $0.log() },
                [0.8047189562170501, 1.112311775762167, 0.45814536593707755],
                [1.1071487177940904, 2.976443976175166, -1.892546881191539]
            ),
            (
                "log2", { try $0.log2() },
                [1.160964047443681, 1.604726682814475, 0.6609640474436812],
                [1.5972779646881086, 4.29410096391174, -2.7303680001449075]
            ),
            (
                "log10", { try $0.log10() },
                [0.3494850021680094, 0.48307086636951635, 0.1989700043360188],
                [0.4808285787842341, 1.2926531945470485, -0.8219226672446944]
            ),
            (
                "log1p", { try $0.log1p() },
                [1.039720770839918, 0.7234594914681627, 0.4581453659370776],
                [0.7853981633974483, 2.896613990462929, -1.2490457723982544]
            ),
            (
                "expm1", { try $0.expm1() },
                [-2.1312043837568138, -0.9563077369927189, -0.9570957184062624],
                [2.4717266720048188, 0.02386919206778745, -0.6050112922850016]
            ),
            (
                "sin", { try $0.sin() },
                [3.165778513216168, -0.15913058529843999, -1.1278052468056998],
                [1.9596010414216063, -0.5158804424525267, -1.8686185191826468]
            ),
            (
                "cos", { try $0.cos() },
                [2.0327230070196656, -1.1163412445261518, 2.064433656760715],
                [-3.0518977991518, 0.0735369737112366, -1.0208309495976966]
            ),
            (
                "tan", { try $0.tan() },
                [0.03381282607989669, 0.11162105077158344, -0.07932445480395668],
                [1.0147936161466333, 0.46946999342588536, -0.9443729864226215]
            ),
            (
                "arcsin", { try $0.arcsin() },
                [0.42707858639247603, -1.3961498617094474, -0.2734872901415568],
                [1.5285709194809984, 1.7789904938267687, -1.226456871251406]
            ),
            (
                "arccos", { try $0.arccos() },
                [1.1437177404024206, 2.9669461885043438, 1.8442836169364532],
                [-1.5285709194809984, -1.7789904938267687, 1.226456871251406]
            ),
            (
                "arctan", { try $0.arctan() },
                [1.3389725222944935, -1.2563981835871803, -1.2767950250211129],
                [0.40235947810852507, 0.048936144281523826, -0.6412373393653842]
            ),
            (
                "sinh", { try $0.sinh() },
                [-0.4890562590412937, -8.791512343493714, -0.03686082371280446],
                [1.4031192506220405, 4.826694274810821, -1.1248012470579227]
            ),
            (
                "cosh", { try $0.cosh() },
                [-0.64214812471552, 8.835204606500996, 0.07976510530654189],
                [1.0686074213827783, -4.802825082743033, 0.5197899547729212]
            ),
            (
                "tanh", { try $0.tanh() },
                [1.1667362572409197, -0.9973163652832021, -2.1247991277429965],
                [-0.24345820118572525, 0.0041604265928938304, -0.2551492218136516]
            ),
            (
                "arcsinh", { try $0.arcsinh() },
                [1.4693517443681852, -1.8301947623375088, -1.0693110431581105],
                [1.0634400235777521, 0.1570045947889423, -1.1711572594583726]
            ),
            (
                "arccosh", { try $0.arccosh() },
                [1.5285709194809984, 1.7789904938267687, 1.226456871251406],
                [1.1437177404024206, 2.9669461885043438, -1.8442836169364532]
            ),
            (
                "arctanh", { try $0.arctanh() },
                [0.1732867951399863, -0.33529348145985527, -0.14694666622552977],
                [1.1780972450961724, 1.5104844925048453, -1.0172219678978514]
            ),
            (
                "sign", { try $0.sign() },
                [0.4472135954999579, -0.9863939238321437, -0.31622776601683794],
                [0.8944271909999159, 0.1643989873053573, -0.9486832980505138]
            ),
            (
                "conjugate", { try $0.conjugate() },
                [1.0, -3.0, -0.5],
                [-2.0, -0.5, 1.5]
            ),
        ]
        for (name, function, re, im) in cases {
            try assertClose(function(points), re, im, name)
        }
        try assertClose(points.abs(), [2.23606797749979, 3.0413812651491092, 1.5811388300841898], "abs")
    }

    func testComplexFunctionsOnTheAxes() throws {
        // numpy.<name>([-2+0j, 2+0j, 2j, complex(0, -2)]): several lie on a branch cut
        let axes = try NDArray.complexArray(shape: [4], real: [-2, 2, 0, 0], imag: [0, 0, 2, -2])
        let cases: [(String, Function, [Double], [Double])] = [
            (
                "sqrt", { try $0.sqrt() },
                [0.0, 1.4142135623730951, 1.0, 1.0],
                [1.4142135623730951, 0.0, 1.0, -1.0]
            ),
            (
                "log", { try $0.log() },
                [0.6931471805599453, 0.6931471805599453, 0.6931471805599453, 0.6931471805599453],
                [3.141592653589793, 0.0, 1.5707963267948966, -1.5707963267948966]
            ),
            (
                "arcsin", { try $0.arcsin() },
                [-1.5707963267948966, 1.5707963267948966, 0.0, 0.0],
                [1.3169578969248166, 1.3169578969248166, 1.4436354751788103, -1.4436354751788103]
            ),
            (
                "arccos", { try $0.arccos() },
                [3.141592653589793, 0.0, 1.5707963267948966, 1.5707963267948966],
                [-1.3169578969248166, -1.3169578969248166, -1.4436354751788103, 1.4436354751788103]
            ),
            (
                "arctan", { try $0.arctan() },
                [-1.1071487177940904, 1.1071487177940904, 1.5707963267948966, 1.5707963267948966],
                [0.0, 0.0, 0.5493061443340549, -0.5493061443340549]
            ),
            (
                "arcsinh", { try $0.arcsinh() },
                [-1.4436354751788103, 1.4436354751788103, 1.3169578969248166, 1.3169578969248166],
                [0.0, 0.0, 1.5707963267948966, -1.5707963267948966]
            ),
            (
                "arccosh", { try $0.arccosh() },
                [1.3169578969248166, 1.3169578969248166, 1.4436354751788103, 1.4436354751788103],
                [3.141592653589793, 0.0, 1.5707963267948966, -1.5707963267948966]
            ),
            (
                "arctanh", { try $0.arctanh() },
                [-0.5493061443340549, 0.5493061443340549, 0.0, 0.0],
                [1.5707963267948966, 1.5707963267948966, 1.1071487177940904, -1.1071487177940904]
            ),
        ]
        for (name, function, re, im) in cases {
            try assertClose(function(axes), re, im, name)
        }
    }

    /// Each inverse undoes its function, stays on the principal branch, and gives
    /// mirrored values for mirrored input, on both sides of every branch cut.
    func testComplexInversesOnAGrid() throws {
        let steps = [-3, -1.5, -1, -0.5, -0.0, 0, 0.5, 1, 1.5, 3]
        var re: [Double] = []
        var im: [Double] = []
        for x in steps {
            // At 1 and -1 on the real axis, and i and -i, some functions are infinite.
            for y in steps where hypot(x, y) != 1 {
                re.append(x)
                im.append(y)
            }
        }
        let z = try NDArray.complexArray(shape: [re.count], real: re, imag: im)
        let pairs: [(String, Function, Function)] = [
            ("arcsin", { try $0.arcsin() }, { try $0.sin() }),
            ("arccos", { try $0.arccos() }, { try $0.cos() }),
            ("arctan", { try $0.arctan() }, { try $0.tan() }),
            ("arcsinh", { try $0.arcsinh() }, { try $0.sinh() }),
            ("arccosh", { try $0.arccosh() }, { try $0.cosh() }),
            ("arctanh", { try $0.arctanh() }, { try $0.tanh() }),
            ("sqrt", { try $0.sqrt() }, { try $0.square() }),
        ]
        for (name, inverse, function) in pairs {
            let w = try inverse(z)
            for (got, want) in try zip(function(w).real, re) {
                XCTAssertEqual(got, want, accuracy: 1e-13, "real part, \(name)")
            }
            for (got, want) in try zip(function(w).imag!, im) {
                XCTAssertEqual(got, want, accuracy: 1e-13, "imaginary part, \(name)")
            }
            try XCTAssertTrue(
                NDArray.allclose(inverse(z.conjugate()), w.conjugate(), rtol: 1e-13, atol: 1e-13),
                "\(name) of the conjugate")
        }
        let halfPi = Double.pi / 2 + 1e-15
        try XCTAssertTrue(z.arcsin().real.allSatisfy { abs($0) <= halfPi })
        try XCTAssertTrue(z.arctan().real.allSatisfy { abs($0) <= halfPi })
        try XCTAssertTrue(z.arccos().real.allSatisfy { $0 >= 0 && $0 <= 2 * halfPi })
        try XCTAssertTrue(z.arccosh().real.allSatisfy { $0 >= 0 })
    }

    // MARK: - Helpers

    private func assertClose(
        _ actual: NDArray, _ want: [Double], _ name: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.dtype, .float64, name, file: file, line: line)
        assertClose(actual.real, want, name, file: file, line: line)
    }

    private func assertClose(
        _ actual: NDArray, _ re: [Double], _ im: [Double], _ name: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.dtype, .complex128, name, file: file, line: line)
        assertClose(actual.real, re, "real part of \(name)", file: file, line: line)
        assertClose(actual.imag ?? [], im, "imaginary part of \(name)", file: file, line: line)
    }

    private func assertClose(
        _ actual: [Double], _ want: [Double], _ name: String, file: StaticString, line: UInt
    ) {
        XCTAssertEqual(actual.count, want.count, name, file: file, line: line)
        for (i, (x, y)) in zip(actual, want).enumerated() {
            if y.isNaN {
                XCTAssertTrue(x.isNaN, "\(name) at \(i): \(x)", file: file, line: line)
            } else if y.isInfinite {
                XCTAssertEqual(x, y, "\(name) at \(i)", file: file, line: line)
            } else {
                XCTAssertEqual(
                    x, y, accuracy: 1e-13 * max(1, abs(y)), "\(name) at \(i)", file: file, line: line)
            }
        }
    }
}
