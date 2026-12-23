//
//  NDArrayMathRefusalTests.swift
//  ArraySwiftTests
//
//  Tests for the dtypes that the functions of one array refuse.
//

import XCTest
@testable import ArraySwift

final class NDArrayMathRefusalTests: XCTestCase {

    private typealias Function = (NDArray) throws -> NDArray

    /// Every function that computes a new value from each element, as a method and as a
    /// free function.
    private let functions: [(String, Function, Function?)] = [
        ("abs", { try $0.abs() }, { try abs($0) }),
        ("sqrt", { try $0.sqrt() }, { try sqrt($0) }),
        ("square", { try $0.square() }, { try square($0) }),
        ("sign", { try $0.sign() }, { try sign($0) }),
        ("exp", { try $0.exp() }, { try exp($0) }),
        ("log", { try $0.log() }, { try log($0) }),
        ("log2", { try $0.log2() }, { try log2($0) }),
        ("log10", { try $0.log10() }, { try log10($0) }),
        ("log1p", { try $0.log1p() }, { try log1p($0) }),
        ("expm1", { try $0.expm1() }, { try expm1($0) }),
        ("sin", { try $0.sin() }, { try sin($0) }),
        ("cos", { try $0.cos() }, { try cos($0) }),
        ("tan", { try $0.tan() }, { try tan($0) }),
        ("arcsin", { try $0.arcsin() }, { try arcsin($0) }),
        ("arccos", { try $0.arccos() }, { try arccos($0) }),
        ("arctan", { try $0.arctan() }, { try arctan($0) }),
        ("sinh", { try $0.sinh() }, { try sinh($0) }),
        ("cosh", { try $0.cosh() }, { try cosh($0) }),
        ("tanh", { try $0.tanh() }, { try tanh($0) }),
        ("arcsinh", { try $0.arcsinh() }, { try arcsinh($0) }),
        ("arccosh", { try $0.arccosh() }, { try arccosh($0) }),
        ("arctanh", { try $0.arctanh() }, { try arctanh($0) }),
        ("floor", { try $0.floor() }, { try floor($0) }),
        ("ceil", { try $0.ceil() }, { try ceil($0) }),
        ("round", { try $0.round() }, { try round($0) }),
        ("trunc", { try $0.trunc() }, { try trunc($0) }),
        ("clip", { try $0.clip(min: 0, max: 1) }, { try clip($0, min: 0, max: 1) }),
        ("angle", { try $0.angle() }, { try angle($0) }),
        ("conjugate", { try $0.conjugate() }, { try conj($0) }),
        ("csqrt", { try $0.csqrt() }, nil),
        ("clog", { try $0.clog() }, nil),
    ]

    /// numpy.sin(dates): "ufunc 'sin' not supported for the input types", also when empty.
    func testFunctionsOfValuesRefuseDates() throws {
        for shape in [[2], [0], []] {
            let dates = try NDArray.ones(shape, dtype: .date)
            for (name, method, function) in functions {
                let refusal = NDArrayError.unsupportedDtype(operation: name, dtype: .date)
                assertRefused(try method(dates), refusal, name)
                if let function { assertRefused(try function(dates), refusal, name) }
            }
        }
    }

    /// Of the other dtypes, only complex numbers cannot be rounded to whole ones, and truth
    /// values have no sign: numpy.floor(z), numpy.ceil(z), numpy.trunc(z), numpy.sign(b).
    func testFunctionsOfValuesAcceptNumbers() throws {
        let refused: [String: ArrayDType] = [
            "floor": .complex128, "ceil": .complex128, "trunc": .complex128, "sign": .bool,
        ]
        for shape in [[2, 1], [0], [3, 0], []] {
            for a in try zerosOfEveryDtype(shape) where a.dtype != .date {
                for (name, method, function) in functions {
                    if refused[name] == a.dtype {
                        let refusal = NDArrayError.unsupportedDtype(operation: name, dtype: a.dtype)
                        assertRefused(try method(a), refusal, name)
                        if let function { assertRefused(try function(a), refusal, name) }
                    } else {
                        XCTAssertEqual(try method(a).shape, shape, "\(name) of \(a.dtype)")
                    }
                }
            }
        }
    }

    /// Bounds in the wrong order are not refused: numpy.clip([1, 5], 4, 2) is [2, 2].
    func testClipNeverRefusesItsBounds() throws {
        let a = NDArray([1.0, 5.0])
        XCTAssertEqual(try a.clip(min: 4, max: 2).real, [2, 2])
        for (min, max) in [(Double.nan, 3.0), (2.0, .nan), (.nan, .nan)] {
            XCTAssertTrue(try a.clip(min: min, max: max).real.allSatisfy { $0.isNaN })
        }
        XCTAssertEqual(try a.clip(min: -.infinity, max: .infinity).real, [1, 5])
    }
}
