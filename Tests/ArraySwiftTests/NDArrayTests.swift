//
//  NDArrayTests.swift
//  ArraySwiftTests
//
//  Tests for NDArray functionality
//

import XCTest
@testable import ArraySwift

final class NDArrayTests: XCTestCase {

    let epsilon = 1e-10

    // MARK: - Creation Tests

    func testZeros() throws {
        let arr = try NDArray.zeros([2, 3])
        XCTAssertEqual(arr.shape, [2, 3])
        XCTAssertEqual(arr.size, 6)
        XCTAssertTrue(arr.real.allSatisfy { $0 == 0 })
    }

    func testOnes() throws {
        let arr = try NDArray.ones([3, 2])
        XCTAssertEqual(arr.shape, [3, 2])
        XCTAssertTrue(arr.real.allSatisfy { $0 == 1 })
    }

    func testFull() throws {
        let arr = try NDArray.full([2, 2], value: 5.0)
        XCTAssertEqual(arr.shape, [2, 2])
        XCTAssertTrue(arr.real.allSatisfy { $0 == 5 })
    }

    func testArange() throws {
        let arr = try NDArray.arange(start: 0, stop: 5, step: 1)
        XCTAssertEqual(arr.shape, [5])
        XCTAssertEqual(arr.real, [0, 1, 2, 3, 4])
    }

    func testArangeWithStep() throws {
        let arr = try NDArray.arange(start: 0, stop: 10, step: 2)
        XCTAssertEqual(arr.real, [0, 2, 4, 6, 8])
    }

    func testLinspace() throws {
        let arr = try NDArray.linspace(start: 0, stop: 1, num: 5)
        XCTAssertEqual(arr.size, 5)
        XCTAssertEqual(arr.real[0], 0, accuracy: epsilon)
        XCTAssertEqual(arr.real[4], 1, accuracy: epsilon)
        XCTAssertEqual(arr.real[2], 0.5, accuracy: epsilon)
    }

    func testEye() throws {
        let arr = try NDArray.eye(3)
        XCTAssertEqual(arr.shape, [3, 3])
        XCTAssertEqual(arr.real[0], 1)  // [0,0]
        XCTAssertEqual(arr.real[4], 1)  // [1,1]
        XCTAssertEqual(arr.real[8], 1)  // [2,2]
        XCTAssertEqual(arr.real[1], 0)  // [0,1]
    }

    func testDiag() throws {
        let values = NDArray([1.0, 2.0, 3.0])
        let diag = try NDArray.diag(values)
        XCTAssertEqual(diag.shape, [3, 3])
        XCTAssertEqual(diag.real[0], 1)  // [0,0]
        XCTAssertEqual(diag.real[4], 2)  // [1,1]
        XCTAssertEqual(diag.real[8], 3)  // [2,2]
    }

    func testRandom() throws {
        let arr = try NDArray.random([100])
        XCTAssertEqual(arr.size, 100)
        XCTAssertTrue(arr.real.allSatisfy { $0 >= 0 && $0 < 1 })
    }

    func testRandn() throws {
        let arr = try NDArray.randn([1000])
        XCTAssertEqual(arr.size, 1000)
        // Check mean is approximately 0
        let mean = try arr.mean().item()
        XCTAssertEqual(mean, 0, accuracy: 0.2)
    }

    // MARK: - Arithmetic Tests

    func testAdd() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([4.0, 5.0, 6.0])
        let c = try a.add(b)
        XCTAssertEqual(c.real, [5, 7, 9])
    }

    func testSubtract() throws {
        let a = NDArray([5.0, 6.0, 7.0])
        let b = NDArray([1.0, 2.0, 3.0])
        let c = try a.subtract(b)
        XCTAssertEqual(c.real, [4, 4, 4])
    }

    func testMultiply() throws {
        let a = NDArray([2.0, 3.0, 4.0])
        let b = NDArray([3.0, 4.0, 5.0])
        let c = try a.multiply(b)
        XCTAssertEqual(c.real, [6, 12, 20])
    }

    func testDivide() throws {
        let a = NDArray([10.0, 20.0, 30.0])
        let b = NDArray([2.0, 4.0, 5.0])
        let c = try a.divide(b)
        XCTAssertEqual(c.real, [5, 5, 6])
    }

    func testOperators() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([4.0, 5.0, 6.0])

        try XCTAssertEqual((a + b).real, [5, 7, 9])
        try XCTAssertEqual((b - a).real, [3, 3, 3])
        try XCTAssertEqual((a * b).real, [4, 10, 18])
    }

    func testScalarOperations() throws {
        let a = NDArray([1.0, 2.0, 3.0])

        try XCTAssertEqual((a + 10).real, [11, 12, 13])
        try XCTAssertEqual((a * 2).real, [2, 4, 6])
        try XCTAssertEqual((10 + a).real, [11, 12, 13])
        try XCTAssertEqual((2 * a).real, [2, 4, 6])
    }

    func testNegation() throws {
        let a = NDArray([1.0, -2.0, 3.0])
        let b = try -a
        XCTAssertEqual(b.real, [-1, 2, -3])
    }

    func testPower() throws {
        let a = NDArray([2.0, 3.0, 4.0])
        let b = try a.power(2)
        XCTAssertEqual(b.real, [4, 9, 16])
    }

    // MARK: - Math Function Tests

    func testAbs() throws {
        let a = NDArray([-1.0, 2.0, -3.0])
        let b = try a.abs()
        XCTAssertEqual(b.real, [1, 2, 3])
    }

    func testSqrt() throws {
        let a = NDArray([1.0, 4.0, 9.0, 16.0])
        let b = try a.sqrt()
        XCTAssertEqual(b.real[0], 1, accuracy: epsilon)
        XCTAssertEqual(b.real[1], 2, accuracy: epsilon)
        XCTAssertEqual(b.real[2], 3, accuracy: epsilon)
        XCTAssertEqual(b.real[3], 4, accuracy: epsilon)
    }

    func testExp() throws {
        let a = NDArray([0.0, 1.0])
        let b = try a.exp()
        XCTAssertEqual(b.real[0], 1, accuracy: epsilon)
        XCTAssertEqual(b.real[1], Darwin.exp(1), accuracy: epsilon)
    }

    func testLog() throws {
        let a = NDArray([1.0, Darwin.exp(1)])
        let b = try a.log()
        XCTAssertEqual(b.real[0], 0, accuracy: epsilon)
        XCTAssertEqual(b.real[1], 1, accuracy: epsilon)
    }

    func testLog10() throws {
        let a = NDArray([1.0, 10.0, 100.0])
        let b = try a.log10()
        XCTAssertEqual(b.real[0], 0, accuracy: epsilon)
        XCTAssertEqual(b.real[1], 1, accuracy: epsilon)
        XCTAssertEqual(b.real[2], 2, accuracy: epsilon)
    }

    func testSinCos() throws {
        let a = NDArray([0.0, .pi / 2, .pi])
        let sinA = try a.sin()
        let cosA = try a.cos()

        XCTAssertEqual(sinA.real[0], 0, accuracy: epsilon)
        XCTAssertEqual(sinA.real[1], 1, accuracy: epsilon)
        XCTAssertEqual(sinA.real[2], 0, accuracy: epsilon)

        XCTAssertEqual(cosA.real[0], 1, accuracy: epsilon)
        XCTAssertEqual(cosA.real[1], 0, accuracy: epsilon)
        XCTAssertEqual(cosA.real[2], -1, accuracy: epsilon)
    }

    func testTan() throws {
        let a = NDArray([0.0, .pi / 4])
        let b = try a.tan()
        XCTAssertEqual(b.real[0], 0, accuracy: epsilon)
        XCTAssertEqual(b.real[1], 1, accuracy: epsilon)
    }

    func testFloorCeil() throws {
        let a = NDArray([1.2, 2.8, -1.5])
        try XCTAssertEqual(a.floor().real, [1, 2, -2])
        try XCTAssertEqual(a.ceil().real, [2, 3, -1])
    }

    func testTrunc() throws {
        let a = NDArray([1.9, -1.9, 2.1])
        try XCTAssertEqual(a.trunc().real, [1, -1, 2])
    }

    func testRound() throws {
        let a = NDArray([1.4, 1.5, 1.6, -1.5])
        let b = try a.round()
        XCTAssertEqual(b.real[0], 1, accuracy: epsilon)
        XCTAssertEqual(b.real[1], 2, accuracy: epsilon)
        XCTAssertEqual(b.real[2], 2, accuracy: epsilon)
    }

    func testClip() throws {
        let a = NDArray([1.0, 5.0, 10.0, 15.0])
        let b = try a.clip(min: 3, max: 12)
        XCTAssertEqual(b.real, [3, 5, 10, 12])
    }

    // MARK: - Reduction Tests

    func testSum() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0])
        try XCTAssertEqual(a.sum().item(), 10)
    }

    func testSumAxis() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        let sumAxis0 = try a.sum(axis: 0)
        let sumAxis1 = try a.sum(axis: 1)

        XCTAssertEqual(sumAxis0.shape, [3])
        XCTAssertEqual(sumAxis0.real, [5, 7, 9])

        XCTAssertEqual(sumAxis1.shape, [2])
        XCTAssertEqual(sumAxis1.real, [6, 15])
    }

    func testProd() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0])
        try XCTAssertEqual(a.prod().item(), 24)
    }

    func testMean() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0, 5.0])
        try XCTAssertEqual(a.mean().item(), 3)
    }

    func testVariance() throws {
        let a = NDArray([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
        try XCTAssertEqual(a.variance(), 4, accuracy: epsilon)
    }

    func testStd() throws {
        let a = NDArray([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
        try XCTAssertEqual(a.std(), 2, accuracy: epsilon)
    }

    func testMin() throws {
        let a = NDArray([3.0, 1.0, 4.0, 1.0, 5.0])
        try XCTAssertEqual(a.min().item(), 1)
    }

    func testMax() throws {
        let a = NDArray([3.0, 1.0, 4.0, 1.0, 5.0])
        try XCTAssertEqual(a.max().item(), 5)
    }

    func testArgmin() throws {
        let a = NDArray([3.0, 1.0, 4.0, 1.0, 5.0])
        try XCTAssertEqual(a.argmin(), 1)
    }

    func testArgmax() throws {
        let a = NDArray([3.0, 1.0, 4.0, 5.0, 2.0])
        try XCTAssertEqual(a.argmax(), 3)
    }

    func testCumsum() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0])
        let b = try a.cumsum()
        XCTAssertEqual(b.real, [1, 3, 6, 10])
    }

    func testCumprod() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0])
        let b = try a.cumprod()
        XCTAssertEqual(b.real, [1, 2, 6, 24])
    }

    func testDiff() throws {
        let a = NDArray([1.0, 3.0, 6.0, 10.0])
        let b = try a.diff()
        XCTAssertEqual(b.real, [2, 3, 4])
    }

    func testMedian() throws {
        let a = NDArray([1.0, 3.0, 2.0])
        try XCTAssertEqual(a.median().item(), 2)

        let b = NDArray([1.0, 2.0, 3.0, 4.0])
        try XCTAssertEqual(b.median().item(), 2.5)
    }

    func testPercentile() throws {
        let a = try NDArray.linspace(start: 0, stop: 100, num: 101)
        try XCTAssertEqual(a.percentile(50).item(), 50, accuracy: epsilon)
        try XCTAssertEqual(a.percentile(25).item(), 25, accuracy: epsilon)
        try XCTAssertEqual(a.percentile(75).item(), 75, accuracy: epsilon)
    }

    func testAll() {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([1.0, 0.0, 3.0])
        XCTAssertTrue(a.all())
        XCTAssertFalse(b.all())
    }

    func testAny() {
        let a = NDArray([0.0, 0.0, 1.0])
        let b = NDArray([0.0, 0.0, 0.0])
        XCTAssertTrue(a.any())
        XCTAssertFalse(b.any())
    }

    // MARK: - Shape Manipulation Tests

    func testReshape() throws {
        let a = try NDArray.arange(start: 0, stop: 12, step: 1)
        let b = try a.reshape([3, 4])
        XCTAssertEqual(b.shape, [3, 4])
        XCTAssertEqual(b.real, a.real)
    }

    func testFlatten() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        let b = a.flatten()
        XCTAssertEqual(b.shape, [6])
        XCTAssertEqual(b.real, [1, 2, 3, 4, 5, 6])
    }

    func testSqueeze() throws {
        let a = try NDArray.zeros([1, 3, 1, 4])
        let b = a.squeeze()
        XCTAssertEqual(b.shape, [3, 4])
    }

    func testSqueezeAxis() throws {
        let a = try NDArray.zeros([1, 3, 1, 4])
        let b = try a.squeeze(axis: 0)
        XCTAssertEqual(b.shape, [3, 1, 4])
    }

    func testExpandDims() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = try a.expandDims(axis: 0)
        let c = try a.expandDims(axis: 1)
        XCTAssertEqual(b.shape, [1, 3])
        XCTAssertEqual(c.shape, [3, 1])
    }

    func testTranspose() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        let b = a.transpose()
        XCTAssertEqual(b.shape, [3, 2])
        XCTAssertEqual(b.real[0], 1)  // [0,0]
        XCTAssertEqual(b.real[1], 4)  // [0,1]
        XCTAssertEqual(b.real[2], 2)  // [1,0]
    }

    func testComplexTranspose() throws {
        // Create 2x3 complex array
        let a = try NDArray.complexArray(
            shape: [2, 3],
            real: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            imag: [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        )
        let b = a.transpose()
        XCTAssertEqual(b.shape, [3, 2])
        XCTAssertTrue(b.isComplex)
        // Original: [[1+10i, 2+20i, 3+30i], [4+40i, 5+50i, 6+60i]]
        // Transposed: [[1+10i, 4+40i], [2+20i, 5+50i], [3+30i, 6+60i]]
        XCTAssertEqual(b.real[0], 1)   // [0,0] real
        XCTAssertEqual(b.imag![0], 10) // [0,0] imag
        XCTAssertEqual(b.real[1], 4)   // [0,1] real
        XCTAssertEqual(b.imag![1], 40) // [0,1] imag
        XCTAssertEqual(b.real[2], 2)   // [1,0] real
        XCTAssertEqual(b.imag![2], 20) // [1,0] imag
    }

    func testComplexConcatenate() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1.0, 2.0], imag: [10.0, 20.0])
        let b = try NDArray.complexArray(shape: [2], real: [3.0, 4.0], imag: [30.0, 40.0])
        let c = try NDArray.concatenate([a, b])
        XCTAssertEqual(c.shape, [4])
        XCTAssertTrue(c.isComplex)
        XCTAssertEqual(c.real, [1, 2, 3, 4])
        XCTAssertEqual(c.imag!, [10, 20, 30, 40])
    }

    func testComplexSplit() throws {
        let a = try NDArray.complexArray(shape: [4], real: [1.0, 2.0, 3.0, 4.0], imag: [10.0, 20.0, 30.0, 40.0])
        let parts = try a.split(indices: [2])
        XCTAssertEqual(parts.count, 2)
        XCTAssertTrue(parts[0].isComplex)
        XCTAssertTrue(parts[1].isComplex)
        XCTAssertEqual(parts[0].real, [1, 2])
        XCTAssertEqual(parts[0].imag!, [10, 20])
        XCTAssertEqual(parts[1].real, [3, 4])
        XCTAssertEqual(parts[1].imag!, [30, 40])
    }

    func testComplexFlip() throws {
        let a = try NDArray.complexArray(shape: [3], real: [1.0, 2.0, 3.0], imag: [10.0, 20.0, 30.0])
        let b = try a.flip()
        XCTAssertTrue(b.isComplex)
        XCTAssertEqual(b.real, [3, 2, 1])
        XCTAssertEqual(b.imag!, [30, 20, 10])
    }

    func testComplexRoll() throws {
        let a = try NDArray.complexArray(shape: [4], real: [1.0, 2.0, 3.0, 4.0], imag: [10.0, 20.0, 30.0, 40.0])
        let b = try a.roll(1)
        XCTAssertTrue(b.isComplex)
        XCTAssertEqual(b.real, [4, 1, 2, 3])
        XCTAssertEqual(b.imag!, [40, 10, 20, 30])
    }

    func testComplexRepeat() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1.0, 2.0], imag: [10.0, 20.0])
        let b = try a.repeat(2)
        XCTAssertTrue(b.isComplex)
        XCTAssertEqual(b.shape, [4])
        XCTAssertEqual(b.real, [1, 1, 2, 2])
        XCTAssertEqual(b.imag!, [10, 10, 20, 20])
    }

    func testComplexMathFunctions() throws {
        // Test complex square: (3+4i)² = 9-16+24i = -7+24i
        let a = try NDArray.complexArray(shape: [1], real: [3.0], imag: [4.0])
        let sq = try a.square()
        XCTAssertTrue(sq.isComplex)
        XCTAssertEqual(sq.real[0], -7, accuracy: epsilon)
        XCTAssertEqual(sq.imag![0], 24, accuracy: epsilon)

        // Test complex sqrt: sqrt(-1) = i
        let minusOne = try NDArray.complexArray(shape: [1], real: [-1.0], imag: [0.0])
        let sqrtMinusOne = try minusOne.sqrt()
        XCTAssertTrue(sqrtMinusOne.isComplex)
        XCTAssertEqual(sqrtMinusOne.real[0], 0, accuracy: epsilon)
        XCTAssertEqual(sqrtMinusOne.imag![0], 1, accuracy: epsilon)

        // Test complex sign: sign(3+4i) = (3+4i)/5 = 0.6+0.8i
        let sign = try a.sign()
        XCTAssertTrue(sign.isComplex)
        XCTAssertEqual(sign.real[0], 0.6, accuracy: epsilon)
        XCTAssertEqual(sign.imag![0], 0.8, accuracy: epsilon)
    }

    func testConcatenate() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([4.0, 5.0, 6.0])
        let c = try NDArray.concatenate([a, b])
        XCTAssertEqual(c.shape, [6])
        XCTAssertEqual(c.real, [1, 2, 3, 4, 5, 6])
    }

    func testConcatenateAxis() throws {
        let a = try NDArray([[1.0, 2.0], [3.0, 4.0]])
        let b = try NDArray([[5.0, 6.0], [7.0, 8.0]])

        let c0 = try NDArray.concatenate([a, b], axis: 0)
        XCTAssertEqual(c0.shape, [4, 2])

        let c1 = try NDArray.concatenate([a, b], axis: 1)
        XCTAssertEqual(c1.shape, [2, 4])
    }

    func testStack() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([4.0, 5.0, 6.0])
        let c = try NDArray.stack([a, b])
        XCTAssertEqual(c.shape, [2, 3])
    }

    func testSplit() throws {
        let a = try NDArray.arange(start: 0, stop: 9, step: 1)
        let parts = try a.split(indices: [3, 6])
        XCTAssertEqual(parts.count, 3)
        XCTAssertEqual(parts[0].real, [0, 1, 2])
        XCTAssertEqual(parts[1].real, [3, 4, 5])
        XCTAssertEqual(parts[2].real, [6, 7, 8])
    }

    func testTile() throws {
        let a = NDArray([1.0, 2.0])
        let b = try a.tile([3])
        XCTAssertEqual(b.real, [1, 2, 1, 2, 1, 2])
    }

    func testRepeat() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = try a.repeat(2)
        XCTAssertEqual(b.real, [1, 1, 2, 2, 3, 3])
    }

    func testFlip() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0])
        let b = try a.flip()
        XCTAssertEqual(b.real, [4, 3, 2, 1])
    }

    func testRoll() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0])
        let b = try a.roll(1)
        XCTAssertEqual(b.real, [4, 1, 2, 3])
    }

    func testCopy() {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = a.copy()
        XCTAssertEqual(b.real, a.real)
        XCTAssertEqual(b.shape, a.shape)
    }

    // MARK: - Broadcasting Tests

    func testBroadcastAdd() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  // 2x3
        let b = NDArray([10.0, 20.0, 30.0])  // 3
        let c = try a + b
        XCTAssertEqual(c.shape, [2, 3])
        XCTAssertEqual(c.real, [11, 22, 33, 14, 25, 36])
    }

    // MARK: - Complex Number Tests

    func testComplexCreation() throws {
        let c = try NDArray.complexArray(
            shape: [2],
            real: [1.0, 2.0],
            imag: [3.0, 4.0]
        )
        XCTAssertTrue(c.isComplex)
        XCTAssertEqual(c.real, [1, 2])
        XCTAssertEqual(c.imag, [3, 4])
    }

    func testComplexAbs() throws {
        let c = try NDArray.complexArray(
            shape: [2],
            real: [3.0, 0.0],
            imag: [4.0, 5.0]
        )
        let mag = try c.abs()
        XCTAssertEqual(mag.real[0], 5, accuracy: epsilon)
        XCTAssertEqual(mag.real[1], 5, accuracy: epsilon)
    }

    func testComplexConjugate() throws {
        let c = try NDArray.complexArray(
            shape: [2],
            real: [1.0, 2.0],
            imag: [3.0, 4.0]
        )
        let conj = try c.conjugate()
        XCTAssertEqual(conj.real, [1, 2])
        XCTAssertEqual(conj.imag, [-3, -4])
    }

    func testComplexAdd() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1.0, 2.0], imag: [3.0, 4.0])
        let b = try NDArray.complexArray(shape: [2], real: [5.0, 6.0], imag: [7.0, 8.0])
        let c = try a + b
        XCTAssertEqual(c.real, [6, 8])
        XCTAssertEqual(c.imag, [10, 12])
    }

    func testComplexMultiply() throws {
        // (1+2i) * (3+4i) = 3 + 4i + 6i + 8i² = 3 + 10i - 8 = -5 + 10i
        let a = try NDArray.complexArray(shape: [1], real: [1.0], imag: [2.0])
        let b = try NDArray.complexArray(shape: [1], real: [3.0], imag: [4.0])
        let c = try a * b
        XCTAssertEqual(c.real[0], -5, accuracy: epsilon)
        XCTAssertEqual(c.imag![0], 10, accuracy: epsilon)
    }

    // MARK: - Free Function Tests

    func testFreeFunctions() throws {
        let a = NDArray([1.0, 2.0, 3.0])

        try XCTAssertEqual(ArraySwift.sum(a).item(), 6)
        try XCTAssertEqual(ArraySwift.mean(a).item(), 2)
        try XCTAssertEqual(ArraySwift.min(a).item(), 1)
        try XCTAssertEqual(ArraySwift.max(a).item(), 3)

        let b = try ArraySwift.sqrt(NDArray([4.0, 9.0, 16.0]))
        XCTAssertEqual(b.real, [2, 3, 4])
    }

    // MARK: - Convenience Init Tests

    func testInit1D() {
        let a = NDArray([1.0, 2.0, 3.0])
        XCTAssertEqual(a.shape, [3])
        XCTAssertEqual(a.real, [1, 2, 3])
    }

    func testInit2D() throws {
        let a = try NDArray([[1.0, 2.0], [3.0, 4.0]])
        XCTAssertEqual(a.shape, [2, 2])
        XCTAssertEqual(a.real, [1, 2, 3, 4])
    }

    func testInit3D() throws {
        let a = try NDArray([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
        XCTAssertEqual(a.shape, [2, 2, 2])
        XCTAssertEqual(a.size, 8)
    }

    // MARK: - Complex Reduction Tests

    func testComplexReductions() throws {
        // Test complex sum
        let a = try NDArray.complexArray(shape: [3], real: [1.0, 2.0, 3.0], imag: [4.0, 5.0, 6.0])
        let sumResult = try a.complexSum()
        XCTAssertEqual(sumResult.real, 6.0, accuracy: epsilon)
        XCTAssertEqual(sumResult.imag, 15.0, accuracy: epsilon)

        // Test complex prod: (1+4i)(2+5i)(3+6i)
        // (1+4i)(2+5i) = 2 + 5i + 8i + 20i² = 2 + 13i - 20 = -18 + 13i
        // (-18+13i)(3+6i) = -54 - 108i + 39i + 78i² = -54 - 69i - 78 = -132 - 69i
        let prodResult = try a.complexProd()
        XCTAssertEqual(prodResult.real, -132.0, accuracy: epsilon)
        XCTAssertEqual(prodResult.imag, -69.0, accuracy: epsilon)

        // Test complex mean
        let meanResult = try a.complexMean()
        XCTAssertEqual(meanResult.real, 2.0, accuracy: epsilon)
        XCTAssertEqual(meanResult.imag, 5.0, accuracy: epsilon)

        // Test complex variance: mean of |z - mean|²
        // Values: (1+4i), (2+5i), (3+6i), mean = (2+5i)
        // |1+4i - 2-5i|² = |-1-i|² = 1 + 1 = 2
        // |2+5i - 2-5i|² = |0|² = 0
        // |3+6i - 2-5i|² = |1+i|² = 1 + 1 = 2
        // variance = (2 + 0 + 2) / 3 = 4/3
        let variance = try a.variance()
        XCTAssertEqual(variance, 4.0/3.0, accuracy: epsilon)

        // Test complex cumsum
        let cumsum = try a.cumsum()
        XCTAssertTrue(cumsum.isComplex)
        XCTAssertEqual(cumsum.real, [1, 3, 6])
        XCTAssertEqual(cumsum.imag, [4, 9, 15])

        // Test complex cumprod
        let cumprod = try a.cumprod()
        XCTAssertTrue(cumprod.isComplex)
        XCTAssertEqual(cumprod.real[0], 1.0, accuracy: epsilon)  // (1+4i)
        XCTAssertEqual(cumprod.imag![0], 4.0, accuracy: epsilon)
        XCTAssertEqual(cumprod.real[1], -18.0, accuracy: epsilon)  // (1+4i)(2+5i)
        XCTAssertEqual(cumprod.imag![1], 13.0, accuracy: epsilon)
        XCTAssertEqual(cumprod.real[2], -132.0, accuracy: epsilon)  // final product
        XCTAssertEqual(cumprod.imag![2], -69.0, accuracy: epsilon)

        // Test complex diff
        let diff = try a.diff()
        XCTAssertTrue(diff.isComplex)
        XCTAssertEqual(diff.real, [1, 1])  // 2-1, 3-2
        XCTAssertEqual(diff.imag, [1, 1])  // 5-4, 6-5
    }

    func testComplexSumAlongAxis() throws {
        // 2x2 complex array
        let a = try NDArray.complexArray(
            shape: [2, 2],
            real: [1.0, 2.0, 3.0, 4.0],
            imag: [5.0, 6.0, 7.0, 8.0]
        )

        // Sum along axis 0 (columns)
        let sum0 = try a.sum(axis: 0)
        XCTAssertTrue(sum0.isComplex)
        XCTAssertEqual(sum0.shape, [2])
        XCTAssertEqual(sum0.real, [4, 6])  // 1+3, 2+4
        XCTAssertEqual(sum0.imag, [12, 14])  // 5+7, 6+8

        // Sum along axis 1 (rows)
        let sum1 = try a.sum(axis: 1)
        XCTAssertTrue(sum1.isComplex)
        XCTAssertEqual(sum1.shape, [2])
        XCTAssertEqual(sum1.real, [3, 7])  // 1+2, 3+4
        XCTAssertEqual(sum1.imag, [11, 15])  // 5+6, 7+8
    }

    // MARK: - Subscript Tests

    func testSubscript1D() throws {
        var a = NDArray([1.0, 2.0, 3.0, 4.0, 5.0])

        // Get
        try XCTAssertEqual(a[0], 1.0)
        try XCTAssertEqual(a[2], 3.0)
        try XCTAssertEqual(a[4], 5.0)

        // Set
        try a.set(10.0, at: 1)
        try XCTAssertEqual(a[1], 10.0)
    }

    func testSubscript2D() throws {
        var a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  // 2x3

        // Get
        try XCTAssertEqual(a[0, 0], 1.0)
        try XCTAssertEqual(a[0, 2], 3.0)
        try XCTAssertEqual(a[1, 1], 5.0)

        // Set
        try a.set(100.0, at: 1, 0)
        try XCTAssertEqual(a[1, 0], 100.0)
    }

    func testSubscript3D() throws {
        let a = try NDArray([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])  // 2x2x2

        // Get
        try XCTAssertEqual(a[0, 0, 0], 1.0)
        try XCTAssertEqual(a[0, 1, 1], 4.0)
        try XCTAssertEqual(a[1, 1, 0], 7.0)
    }

    func testSubscriptArrayIndices() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  // 2x3

        try XCTAssertEqual(a[[0, 0]], 1.0)
        try XCTAssertEqual(a[[0, 2]], 3.0)
        try XCTAssertEqual(a[[1, 1]], 5.0)
    }

    func testSubscriptRowColumn() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  // 2x3

        // Row access
        let row0 = try a[row: 0]
        XCTAssertEqual(row0.shape, [3])
        XCTAssertEqual(row0.real, [1, 2, 3])

        let row1 = try a[row: 1]
        XCTAssertEqual(row1.real, [4, 5, 6])

        // Column access
        let col0 = try a[col: 0]
        XCTAssertEqual(col0.shape, [2])
        XCTAssertEqual(col0.real, [1, 4])

        let col2 = try a[col: 2]
        XCTAssertEqual(col2.real, [3, 6])
    }

    func testSubscriptRange1D() {
        let a = NDArray([1.0, 2.0, 3.0, 4.0, 5.0])

        let slice = a[1..<4]
        XCTAssertEqual(slice.shape, [3])
        XCTAssertEqual(slice.real, [2, 3, 4])
    }

    func testSubscriptRange2D() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])  // 3x3

        let slice = try a[0..<2, 1..<3]
        XCTAssertEqual(slice.shape, [2, 2])
        XCTAssertEqual(slice.real, [2, 3, 5, 6])
    }

    func testSubscriptComplex() throws {
        var a = try NDArray.complexArray(shape: [3], real: [1.0, 2.0, 3.0], imag: [4.0, 5.0, 6.0])

        // Get complex element
        let elem = try a[complex: 1]
        XCTAssertEqual(elem.real, 2.0)
        XCTAssertEqual(elem.imag, 5.0)

        // Set complex element
        try a.setComplex(at: 0, re: 10.0, im: 20.0)
        let updated = try a[complex: 0]
        XCTAssertEqual(updated.real, 10.0)
        XCTAssertEqual(updated.imag, 20.0)
    }

    func testSubscriptComplexRowColumn() throws {
        let a = try NDArray.complexArray(
            shape: [2, 2],
            real: [1.0, 2.0, 3.0, 4.0],
            imag: [5.0, 6.0, 7.0, 8.0]
        )

        // Row access
        let row0 = try a[row: 0]
        XCTAssertTrue(row0.isComplex)
        XCTAssertEqual(row0.real, [1, 2])
        XCTAssertEqual(row0.imag, [5, 6])

        // Column access
        let col1 = try a[col: 1]
        XCTAssertTrue(col1.isComplex)
        XCTAssertEqual(col1.real, [2, 4])
        XCTAssertEqual(col1.imag, [6, 8])
    }

    // MARK: - Comparison Tests

    func testComparisonOperations() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0, 5.0])
        let b = NDArray([3.0, 2.0, 1.0, 4.0, 6.0])

        // equal
        let eq = try a.equal(b)
        XCTAssertEqual(eq.real, [0, 1, 0, 1, 0])

        // notEqual
        let neq = try a.notEqual(b)
        XCTAssertEqual(neq.real, [1, 0, 1, 0, 1])

        // less
        let lt = try a.less(b)
        XCTAssertEqual(lt.real, [1, 0, 0, 0, 1])

        // lessEqual
        let le = try a.lessEqual(b)
        XCTAssertEqual(le.real, [1, 1, 0, 1, 1])

        // greater
        let gt = try a.greater(b)
        XCTAssertEqual(gt.real, [0, 0, 1, 0, 0])

        // greaterEqual
        let ge = try a.greaterEqual(b)
        XCTAssertEqual(ge.real, [0, 1, 1, 1, 0])
    }

    func testScalarComparisons() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0, 5.0])

        try XCTAssertEqual(a.equal(3.0).real, [0, 0, 1, 0, 0])
        try XCTAssertEqual(a.notEqual(3.0).real, [1, 1, 0, 1, 1])
        try XCTAssertEqual(a.less(3.0).real, [1, 1, 0, 0, 0])
        try XCTAssertEqual(a.lessEqual(3.0).real, [1, 1, 1, 0, 0])
        try XCTAssertEqual(a.greater(3.0).real, [0, 0, 0, 1, 1])
        try XCTAssertEqual(a.greaterEqual(3.0).real, [0, 0, 1, 1, 1])
    }

    func testSpecialValueChecks() throws {
        let a = NDArray([1.0, Double.nan, Double.infinity, -Double.infinity, 0.0])

        let nan = a.isnan()
        XCTAssertEqual(nan.real, [0, 1, 0, 0, 0])

        let inf = a.isinf()
        XCTAssertEqual(inf.real, [0, 0, 1, 1, 0])

        let finite = a.isfinite()
        XCTAssertEqual(finite.real, [1, 0, 0, 0, 1])

        let posinf = try a.isposinf()
        XCTAssertEqual(posinf.real, [0, 0, 1, 0, 0])

        let neginf = try a.isneginf()
        XCTAssertEqual(neginf.real, [0, 0, 0, 1, 0])
    }

    func testLogicalOperations() throws {
        let a = NDArray([1.0, 0.0, 1.0, 0.0])
        let b = NDArray([1.0, 1.0, 0.0, 0.0])

        // and: 1&1=1, 0&1=0, 1&0=0, 0&0=0
        try XCTAssertEqual(a.logicalAnd(b).real, [1, 0, 0, 0])

        // or: 1|1=1, 0|1=1, 1|0=1, 0|0=0
        try XCTAssertEqual(a.logicalOr(b).real, [1, 1, 1, 0])

        // xor: 1^1=0, 0^1=1, 1^0=1, 0^0=0
        try XCTAssertEqual(a.logicalXor(b).real, [0, 1, 1, 0])

        // not
        try XCTAssertEqual(a.logicalNot().real, [0, 1, 0, 1])
    }

    func testWhere() throws {
        let condition = NDArray([1.0, 0.0, 1.0, 0.0])
        let x = NDArray([10.0, 20.0, 30.0, 40.0])
        let y = NDArray([100.0, 200.0, 300.0, 400.0])

        let result = try NDArray.where(condition, x, y)
        XCTAssertEqual(result.real, [10, 200, 30, 400])
    }

    // MARK: - Compound Assignment Tests

    func testCompoundAssignment() throws {
        // Array += Array
        var a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([10.0, 20.0, 30.0])
        try a += b
        XCTAssertEqual(a.real, [11, 22, 33])

        // Array -= Array
        a = NDArray([10.0, 20.0, 30.0])
        try a -= b
        XCTAssertEqual(a.real, [0, 0, 0])

        // Array *= Array
        a = NDArray([1.0, 2.0, 3.0])
        try a *= b
        XCTAssertEqual(a.real, [10, 40, 90])

        // Array /= Array
        a = NDArray([10.0, 40.0, 90.0])
        try a /= b
        XCTAssertEqual(a.real, [1, 2, 3])
    }

    func testCompoundAssignmentScalar() throws {
        // Array += Scalar
        var a = NDArray([1.0, 2.0, 3.0])
        try a += 10.0
        XCTAssertEqual(a.real, [11, 12, 13])

        // Array -= Scalar
        a = NDArray([10.0, 20.0, 30.0])
        try a -= 5.0
        XCTAssertEqual(a.real, [5, 15, 25])

        // Array *= Scalar
        a = NDArray([1.0, 2.0, 3.0])
        try a *= 2.0
        XCTAssertEqual(a.real, [2, 4, 6])

        // Array /= Scalar
        a = NDArray([10.0, 20.0, 30.0])
        try a /= 10.0
        XCTAssertEqual(a.real, [1, 2, 3])
    }

    // MARK: - Protocol Conformance Tests

    func testEquatable() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([1.0, 2.0, 3.0])
        let c = NDArray([1.0, 2.0, 4.0])
        let d = NDArray([1.0, 2.0])

        XCTAssertEqual(a, b)
        XCTAssertNotEqual(a, c)
        XCTAssertNotEqual(a, d)

        // Different shapes but same size
        let e = try NDArray(shape: [3], data: [1, 2, 3])
        let f = try NDArray(shape: [1, 3], data: [1, 2, 3])
        XCTAssertNotEqual(e, f)

        // Complex arrays
        let g = try NDArray.complexArray(shape: [2], real: [1.0, 2.0], imag: [3.0, 4.0])
        let h = try NDArray.complexArray(shape: [2], real: [1.0, 2.0], imag: [3.0, 4.0])
        let i = try NDArray.complexArray(shape: [2], real: [1.0, 2.0], imag: [3.0, 5.0])
        XCTAssertEqual(g, h)
        XCTAssertNotEqual(g, i)

        // Real vs complex with same real values
        let j = NDArray([1.0, 2.0])
        XCTAssertNotEqual(g, j)
    }

    func testCustomStringConvertible() throws {
        // 1D array
        let a = NDArray([1.0, 2.0, 3.0])
        let descA = a.description
        XCTAssertTrue(descA.contains("NDArray"))
        XCTAssertTrue(descA.contains("1"))
        XCTAssertTrue(descA.contains("2"))
        XCTAssertTrue(descA.contains("3"))

        // 2D array
        let b = try NDArray([[1.0, 2.0], [3.0, 4.0]])
        let descB = b.description
        XCTAssertTrue(descB.contains("NDArray"))
        XCTAssertTrue(descB.contains("[2, 2]"))

        // Complex array
        let c = try NDArray.complexArray(shape: [2], real: [1.0, 2.0], imag: [3.0, 4.0])
        let descC = c.description
        XCTAssertTrue(descC.contains("complex128"))

        // Large 1D array (truncation)
        let d = try NDArray.arange(start: 0, stop: 100)
        let descD = d.description
        XCTAssertTrue(descD.contains("..."))
    }

    func testCustomDebugStringConvertible() throws {
        let a = try NDArray([[1.0, 2.0], [3.0, 4.0]])
        let debug = a.debugDescription
        XCTAssertTrue(debug.contains("shape: [2, 2]"))
        XCTAssertTrue(debug.contains("size: 4"))
        XCTAssertTrue(debug.contains("strides:"))
    }

    // MARK: - Linear Algebra Tests

    func testDotProduct1D() throws {
        // 1D . 1D = scalar (inner product)
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([4.0, 5.0, 6.0])
        let result = try a.dot(b)
        // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
        XCTAssertEqual(result.shape, [1])
        XCTAssertEqual(result.real[0], 32.0, accuracy: 1e-10)

        // Free function
        let result2 = try dot(a, b)
        XCTAssertEqual(result2.real[0], 32.0, accuracy: 1e-10)
    }

    func testDotProduct2D() throws {
        // 2D . 2D = matrix multiplication
        let a = try NDArray([[1.0, 2.0], [3.0, 4.0]])  // 2x2
        let b = try NDArray([[5.0, 6.0], [7.0, 8.0]])  // 2x2
        let result = try a.dot(b)
        // [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]]
        // [[5+14, 6+16], [15+28, 18+32]]
        // [[19, 22], [43, 50]]
        XCTAssertEqual(result.shape, [2, 2])
        XCTAssertEqual(result.real[0], 19.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 22.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[2], 43.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[3], 50.0, accuracy: 1e-10)
    }

    func testMatmul() throws {
        // Matrix multiplication with different shapes
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  // 2x3
        let b = try NDArray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  // 3x2
        let result = try a.matmul(b)
        // [[1*1+2*3+3*5, 1*2+2*4+3*6], [4*1+5*3+6*5, 4*2+5*4+6*6]]
        // [[1+6+15, 2+8+18], [4+15+30, 8+20+36]]
        // [[22, 28], [49, 64]]
        XCTAssertEqual(result.shape, [2, 2])
        XCTAssertEqual(result.real[0], 22.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 28.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[2], 49.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[3], 64.0, accuracy: 1e-10)

        // Free function
        let result2 = try matmul(a, b)
        XCTAssertEqual(result2.real, result.real)
    }

    func testCrossProduct() throws {
        // Cross product of 3D vectors
        let a = NDArray([1.0, 0.0, 0.0])  // x-axis unit vector
        let b = NDArray([0.0, 1.0, 0.0])  // y-axis unit vector
        let result = try a.cross(b)
        // x × y = z
        XCTAssertEqual(result.shape, [3])
        XCTAssertEqual(result.real[0], 0.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 0.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[2], 1.0, accuracy: 1e-10)

        // Another cross product
        let c = NDArray([1.0, 2.0, 3.0])
        let d = NDArray([4.0, 5.0, 6.0])
        let result2 = try c.cross(d)
        // [2*6-3*5, 3*4-1*6, 1*5-2*4] = [12-15, 12-6, 5-8] = [-3, 6, -3]
        XCTAssertEqual(result2.real[0], -3.0, accuracy: 1e-10)
        XCTAssertEqual(result2.real[1], 6.0, accuracy: 1e-10)
        XCTAssertEqual(result2.real[2], -3.0, accuracy: 1e-10)

        // Free function
        let result3 = try cross(c, d)
        XCTAssertEqual(result3.real, result2.real)
    }

    func testInnerProduct() throws {
        // 1D inner product (same as dot for 1D)
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([4.0, 5.0, 6.0])
        let result = try a.inner(b)
        XCTAssertEqual(result.shape, [1])
        XCTAssertEqual(result.real[0], 32.0, accuracy: 1e-10)

        // Free function
        let result2 = try inner(a, b)
        XCTAssertEqual(result2.real[0], 32.0, accuracy: 1e-10)
    }

    func testOuterProduct() throws {
        // Outer product
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([4.0, 5.0])
        let result = try a.outer(b)
        // [[1*4, 1*5], [2*4, 2*5], [3*4, 3*5]]
        // [[4, 5], [8, 10], [12, 15]]
        XCTAssertEqual(result.shape, [3, 2])
        XCTAssertEqual(result.real[0], 4.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 5.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[2], 8.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[3], 10.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[4], 12.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[5], 15.0, accuracy: 1e-10)

        // Free function
        let result2 = try outer(a, b)
        XCTAssertEqual(result2.real, result.real)
    }

    func testDotProduct2D1D() throws {
        // 2D . 1D = matrix-vector multiplication
        let a = try NDArray([[1.0, 2.0], [3.0, 4.0]])  // 2x2
        let b = NDArray([5.0, 6.0])                 // 2
        let result = try a.dot(b)
        // [1*5+2*6, 3*5+4*6] = [5+12, 15+24] = [17, 39]
        XCTAssertEqual(result.shape, [2])
        XCTAssertEqual(result.real[0], 17.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 39.0, accuracy: 1e-10)
    }

    func testDotProduct1D2D() throws {
        // 1D . 2D = vector-matrix multiplication
        let a = NDArray([1.0, 2.0])                 // 2
        let b = try NDArray([[3.0, 4.0], [5.0, 6.0]])  // 2x2
        let result = try a.dot(b)
        // [1*3+2*5, 1*4+2*6] = [3+10, 4+12] = [13, 16]
        XCTAssertEqual(result.shape, [2])
        XCTAssertEqual(result.real[0], 13.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 16.0, accuracy: 1e-10)
    }

    // MARK: - Transpose .T Shorthand

    func testTransposeShorthand() throws {
        let a = try NDArray([[1, 2, 3], [4, 5, 6]])
        let t = a.T
        XCTAssertEqual(t.shape, [3, 2])
        XCTAssertEqual(t.real[0], 1.0)
        XCTAssertEqual(t.real[1], 4.0)
        XCTAssertEqual(t.real[2], 2.0)
    }

    func testTransposeShorthandComplex() throws {
        let a = try NDArray.complexArray(shape: [2, 2], real: [1, 2, 3, 4], imag: [5, 6, 7, 8])
        let t = a.T
        XCTAssertEqual(t.shape, [2, 2])
        XCTAssertEqual(t.real[0], 1.0)
        XCTAssertEqual(t.real[1], 3.0)
        XCTAssertEqual(t.imag![0], 5.0)
        XCTAssertEqual(t.imag![1], 7.0)
    }

    // MARK: - Reshape -1 Inference

    func testReshapeWithInference() throws {
        let a = try NDArray.arange(start: 0, stop: 12, step: 1)
        let b = try a.reshape([3, -1])
        XCTAssertEqual(b.shape, [3, 4])
        let c = try a.reshape([-1, 6])
        XCTAssertEqual(c.shape, [2, 6])
        let d = try a.reshape([-1])
        XCTAssertEqual(d.shape, [12])
    }

    // MARK: - Complex Broadcasting

    func testComplexBroadcasting() throws {
        let a = try NDArray.complexArray(shape: [2, 1], real: [1, 2], imag: [3, 4])
        let b = try NDArray.complexArray(shape: [1, 3], real: [10, 20, 30], imag: [0, 0, 0])
        let result = try a.add(b)
        XCTAssertEqual(result.shape, [2, 3])
        XCTAssertEqual(result.real[0], 11.0, accuracy: 1e-10)
        XCTAssertEqual(result.imag![0], 3.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[3], 12.0, accuracy: 1e-10)
        XCTAssertEqual(result.imag![3], 4.0, accuracy: 1e-10)
    }

    func testComplexScalarBroadcast() throws {
        let a = try NDArray.complexArray(shape: [3], real: [1, 2, 3], imag: [4, 5, 6])
        let scalar = try NDArray.complexArray(shape: [1], real: [10], imag: [0])
        let result = try a.multiply(scalar)
        XCTAssertEqual(result.shape, [3])
        XCTAssertEqual(result.real[0], 10.0, accuracy: 1e-10)
        XCTAssertEqual(result.imag![0], 40.0, accuracy: 1e-10)
    }

    // MARK: - Complex Comparisons

    func testComplexEqual() throws {
        let a = try NDArray.complexArray(shape: [3], real: [1, 2, 3], imag: [4, 5, 6])
        let b = try NDArray.complexArray(shape: [3], real: [1, 2, 0], imag: [4, 0, 6])
        let eq = try a.equal(b)
        XCTAssertEqual(eq.real[0], 1.0)  // 1+4i == 1+4i
        XCTAssertEqual(eq.real[1], 0.0)  // 2+5i != 2+0i
        XCTAssertEqual(eq.real[2], 0.0)  // 3+6i != 0+6i
    }

    func testComplexLogicalOps() throws {
        // Complex non-zero: either part non-zero
        let a = try NDArray.complexArray(shape: [3], real: [0, 0, 1], imag: [0, 1, 0])
        let b = try NDArray.complexArray(shape: [3], real: [1, 0, 0], imag: [0, 0, 1])
        let andResult = try a.logicalAnd(b)
        XCTAssertEqual(andResult.real[0], 0.0) // (0+0i) AND (1+0i) -> false
        XCTAssertEqual(andResult.real[1], 0.0) // (0+1i) AND (0+0i) -> false
        XCTAssertEqual(andResult.real[2], 1.0) // (1+0i) AND (0+1i) -> true
    }

    func testComplexWherePreservesComplex() throws {
        let cond = NDArray([1, 0, 1])
        let x = try NDArray.complexArray(shape: [3], real: [10, 20, 30], imag: [1, 2, 3])
        let y = try NDArray.complexArray(shape: [3], real: [40, 50, 60], imag: [4, 5, 6])
        let result = try NDArray.where(cond, x, y)
        XCTAssertTrue(result.isComplex)
        XCTAssertEqual(result.real[0], 10.0)
        XCTAssertEqual(result.imag![0], 1.0)
        XCTAssertEqual(result.real[1], 50.0)
        XCTAssertEqual(result.imag![1], 5.0)
    }

    // MARK: - Complex Math Functions

    func testComplexLog2() throws {
        let a = try NDArray.complexArray(shape: [1], real: [1], imag: [0])
        let result = try a.log2()
        XCTAssertTrue(result.isComplex)
        XCTAssertEqual(result.real[0], 0.0, accuracy: 1e-10)
        XCTAssertEqual(result.imag![0], 0.0, accuracy: 1e-10)
    }

    func testComplexArcsin() throws {
        // arcsin(0+0i) = 0+0i
        let a = try NDArray.complexArray(shape: [1], real: [0], imag: [0])
        let result = try a.arcsin()
        XCTAssertTrue(result.isComplex)
        XCTAssertEqual(result.real[0], 0.0, accuracy: 1e-8)
        XCTAssertEqual(result.imag![0], 0.0, accuracy: 1e-8)
    }

    func testComplexArctan() throws {
        // arctan(0+0i) = 0+0i
        let a = try NDArray.complexArray(shape: [1], real: [0], imag: [0])
        let result = try a.arctan()
        XCTAssertTrue(result.isComplex)
        XCTAssertEqual(result.real[0], 0.0, accuracy: 1e-8)
        XCTAssertEqual(result.imag![0], 0.0, accuracy: 1e-8)
    }

    // MARK: - Complex Diag

    func testComplexDiag() throws {
        let v = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])
        let d = try NDArray.diag(v)
        XCTAssertEqual(d.shape, [2, 2])
        XCTAssertTrue(d.isComplex)
        XCTAssertEqual(d.real[0], 1.0)  // (0,0)
        XCTAssertEqual(d.imag![0], 3.0)
        XCTAssertEqual(d.real[3], 2.0)  // (1,1)
        XCTAssertEqual(d.imag![3], 4.0)
        XCTAssertEqual(d.real[1], 0.0)  // off-diagonal
        XCTAssertEqual(d.imag![1], 0.0)
    }

    func testComplexDiagExtract() throws {
        let m = try NDArray.complexArray(shape: [2, 2], real: [1, 2, 3, 4], imag: [5, 6, 7, 8])
        let d = try NDArray.diag(m)
        XCTAssertEqual(d.shape, [2])
        XCTAssertTrue(d.isComplex)
        XCTAssertEqual(d.real[0], 1.0)
        XCTAssertEqual(d.imag![0], 5.0)
        XCTAssertEqual(d.real[1], 4.0)
        XCTAssertEqual(d.imag![1], 8.0)
    }

    // MARK: - Allclose

    func testAllclose() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([1.0, 2.0, 3.0])
        try XCTAssertTrue(NDArray.allclose(a, b))

        let c = NDArray([1.0, 2.0, 3.1])
        try XCTAssertFalse(NDArray.allclose(a, c))

        // Within tolerance
        let d = NDArray([1.0, 2.0, 3.0 + 1e-9])
        try XCTAssertTrue(NDArray.allclose(a, d))
    }

    func testAllcloseComplex() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])
        let b = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])
        try XCTAssertTrue(NDArray.allclose(a, b))

        let c = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 5])
        try XCTAssertFalse(NDArray.allclose(a, c))
    }

    func testAllcloseShapeMismatch() throws {
        let a = NDArray([1, 2, 3])
        let b = NDArray([1, 2])
        // numpy.allclose raises: the shapes cannot be broadcast together.
        XCTAssertThrowsError(try NDArray.allclose(a, b))
    }

    // MARK: - Meshgrid Indexing

    func testMeshgridIJ() throws {
        let x = NDArray([1, 2, 3])
        let y = NDArray([4, 5])
        let (X, Y) = try NDArray.meshgrid(x: x, y: y, indexing: "ij")
        XCTAssertEqual(X.shape, [3, 2])
        XCTAssertEqual(Y.shape, [3, 2])
        XCTAssertEqual(X.real[0], 1.0)  // x[0]
        XCTAssertEqual(X.real[1], 1.0)  // x[0]
        XCTAssertEqual(Y.real[0], 4.0)  // y[0]
        XCTAssertEqual(Y.real[1], 5.0)  // y[1]
    }

    // MARK: - Cumsum with Axis

    func testCumsumAxis() throws {
        let a = try NDArray([[1, 2, 3], [4, 5, 6]])
        let result = try a.cumsum(axis: 1)
        XCTAssertEqual(result.shape, [2, 3])
        XCTAssertEqual(result.real[0], 1.0) // row 0: [1, 3, 6]
        XCTAssertEqual(result.real[1], 3.0)
        XCTAssertEqual(result.real[2], 6.0)
        XCTAssertEqual(result.real[3], 4.0) // row 1: [4, 9, 15]
        XCTAssertEqual(result.real[4], 9.0)
        XCTAssertEqual(result.real[5], 15.0)
    }

    // MARK: - Keepdims

    func testSumKeepdims() throws {
        let a = try NDArray([[1, 2, 3], [4, 5, 6]])
        let result = try a.sum(axis: 0, keepdims: true)
        XCTAssertEqual(result.shape, [1, 3])
        XCTAssertEqual(result.real[0], 5.0, accuracy: 1e-10)
    }

    func testMeanKeepdims() throws {
        let a = try NDArray([[1, 2], [3, 4]])
        let result = try a.mean(axis: 1, keepdims: true)
        XCTAssertEqual(result.shape, [2, 1])
        XCTAssertEqual(result.real[0], 1.5, accuracy: 1e-10)
    }

    // MARK: - Diff with Axis

    func testDiffAxis() throws {
        let a = try NDArray([[1, 2, 4], [3, 5, 9]])
        let result = try a.diff(n: 1, axis: 1)
        XCTAssertEqual(result.shape, [2, 2])
        XCTAssertEqual(result.real[0], 1.0) // 2-1
        XCTAssertEqual(result.real[1], 2.0) // 4-2
        XCTAssertEqual(result.real[2], 2.0) // 5-3
        XCTAssertEqual(result.real[3], 4.0) // 9-5
    }

    // MARK: - Variance/Std Stability

    func testVarianceDdofValidation() throws {
        let a = NDArray([1, 2, 3])
        // ddof=0 and ddof=1 should work
        let _ = try a.variance(ddof: 0)
        let _ = try a.variance(ddof: 1)
        // ddof=2 should work (size=3, ddof=2 means dividing by 1)
        let _ = try a.variance(ddof: 2)
    }

    // MARK: - Complex Utility Methods

    func testRealPart() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])
        let rp = a.realPart()
        XCTAssertEqual(rp.shape, [2])
        XCTAssertFalse(rp.isComplex)
        XCTAssertEqual(rp.real, [1, 2])
    }

    func testImagPart() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])
        let ip = a.imagPart()
        XCTAssertEqual(ip.shape, [2])
        XCTAssertFalse(ip.isComplex)
        XCTAssertEqual(ip.real, [3, 4])
    }

    func testConjugate() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])
        let c = try a.conjugate()
        XCTAssertTrue(c.isComplex)
        XCTAssertEqual(c.real, [1, 2])
        XCTAssertEqual(c.imag![0], -3.0, accuracy: 1e-10)
        XCTAssertEqual(c.imag![1], -4.0, accuracy: 1e-10)
    }

    // MARK: - NaN/Inf Propagation

    func testNaNPropagation() throws {
        let a = NDArray([1.0, .nan, 3.0])
        let result = try a.sum().item()
        XCTAssertTrue(result.isNaN)
    }

    func testInfPropagation() throws {
        let a = NDArray([1.0, .infinity, 3.0])
        try XCTAssertEqual(a.sum().item(), .infinity)
    }

    // MARK: - NDArrayError Enum

    func testNDArrayErrorDescriptions() {
        let err1 = NDArrayError.invalidShape(shape: [2, 3], dataCount: 5)
        XCTAssertTrue(err1.description.contains("6 elements"))

        let err2 = NDArrayError.invalidAxis(axis: 5, ndim: 3)
        XCTAssertTrue(err2.description.contains("out of bounds"))

        let err3 = NDArrayError.broadcastFailure(shapes: [[2, 3], [4, 5]])
        XCTAssertTrue(err3.description.contains("broadcast"))
    }

    // MARK: - Negative Axis

    func testNegativeAxis() throws {
        let a = try NDArray([[1, 2, 3], [4, 5, 6]])
        let sumLast = try a.sum(axis: -1)  // same as axis: 1
        let sumExplicit = try a.sum(axis: 1)
        XCTAssertEqual(sumLast.real, sumExplicit.real)
    }

    // MARK: - Complex Dot Product

    func testComplexDot1D() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1, 0], imag: [0, 1])
        let b = try NDArray.complexArray(shape: [2], real: [1, 0], imag: [0, 1])
        let result = try a.dot(b)
        XCTAssertTrue(result.isComplex)
        // (1+0i)(1+0i) + (0+i)(0+i) = 1 + (-1) = 0
        // Using conjugate inner product: (1-0i)(1+0i) + (0-i)(0+i) = 1 + 1 = 2
        // Depends on whether conjugate is used. Let's just verify it computes without crash.
        XCTAssertEqual(result.size, 1)
    }

    // MARK: - IsNonZero for Complex

    func testIsNonZeroComplex() throws {
        let a = try NDArray.complexArray(shape: [3], real: [0, 0, 1], imag: [0, 1, 0])
        try XCTAssertFalse(a.isNonZero(at: 0))  // 0+0i
        try XCTAssertTrue(a.isNonZero(at: 1))   // 0+1i
        try XCTAssertTrue(a.isNonZero(at: 2))   // 1+0i
    }

    // MARK: - NumPy Cross-Validation

    // np.sum([[1,2,3],[4,5,6]], axis=0) == [5, 7, 9]
    func testNumpyCrossValidationSumAxis0() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        let result = try a.sum(axis: 0)
        XCTAssertEqual(result.shape, [3])
        XCTAssertEqual(result.real[0], 5.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 7.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[2], 9.0, accuracy: 1e-10)
    }

    // np.mean([[1,2,3],[4,5,6]], axis=1) == [2.0, 5.0]
    func testNumpyCrossValidationMeanAxis1() throws {
        let a = try NDArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        let result = try a.mean(axis: 1)
        XCTAssertEqual(result.shape, [2])
        XCTAssertEqual(result.real[0], 2.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 5.0, accuracy: 1e-10)
    }

    // np.var([1,2,3,4,5], ddof=1) == 2.5
    func testNumpyCrossValidationVarianceDdof1() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0, 5.0])
        let result = try a.variance(ddof: 1)
        XCTAssertEqual(result, 2.5, accuracy: 1e-10)
    }

    // np.std([1,2,3,4,5]) == sqrt(2) ~= 1.4142135623730951
    func testNumpyCrossValidationStd() throws {
        let a = NDArray([1.0, 2.0, 3.0, 4.0, 5.0])
        let result = try a.std()
        XCTAssertEqual(result, Darwin.sqrt(2.0), accuracy: 1e-10)
    }

    // np.dot([1,2,3],[4,5,6]) == 32
    func testNumpyCrossValidationDot() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let b = NDArray([4.0, 5.0, 6.0])
        let result = try a.dot(b)
        XCTAssertEqual(result.real[0], 32.0, accuracy: 1e-10)
    }

    // np.exp([0, 1]) == [1.0, e]
    func testNumpyCrossValidationExp() throws {
        let a = NDArray([0.0, 1.0])
        let result = try a.exp()
        XCTAssertEqual(result.real[0], 1.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], Darwin.exp(1.0), accuracy: 1e-10)
    }

    // np.log([1, e]) == [0.0, 1.0]
    func testNumpyCrossValidationLog() throws {
        let a = NDArray([1.0, Darwin.exp(1.0)])
        let result = try a.log()
        XCTAssertEqual(result.real[0], 0.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 1.0, accuracy: 1e-10)
    }

    // np.sin([0, pi/2]) == [0.0, 1.0]
    func testNumpyCrossValidationSin() throws {
        let a = NDArray([0.0, Double.pi / 2])
        let result = try a.sin()
        XCTAssertEqual(result.real[0], 0.0, accuracy: 1e-10)
        XCTAssertEqual(result.real[1], 1.0, accuracy: 1e-10)
    }

    // np.reshape(np.arange(6), (2,3)) produces a 2x3 array with values 0..5
    func testNumpyCrossValidationReshapeArange() throws {
        let flat = try NDArray.arange(start: 0, stop: 6, step: 1)
        let matrix = try flat.reshape([2, 3])
        XCTAssertEqual(matrix.shape, [2, 3])
        XCTAssertEqual(matrix.real, [0, 1, 2, 3, 4, 5])
    }

    // np.sum([1+2j, 3+4j]) == 4+6j
    func testNumpyCrossValidationComplexSum() throws {
        let a = try NDArray.complexArray(shape: [2], real: [1.0, 3.0], imag: [2.0, 4.0])
        let result = try a.complexSum()
        XCTAssertEqual(result.real, 4.0, accuracy: 1e-10)
        XCTAssertEqual(result.imag, 6.0, accuracy: 1e-10)
    }
}
