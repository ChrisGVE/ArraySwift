# Getting Started with ArraySwift

Learn how to create and manipulate N-dimensional arrays.

## Overview

ArraySwift provides a NumPy-inspired API for numerical computing in Swift. This guide covers the basics of creating arrays, performing operations, and working with complex numbers.

## Installation

Add ArraySwift to your Swift package:

```swift
dependencies: [
    .package(url: "https://github.com/ChrisGVE/ArraySwift.git", from: "0.1.0")
]
```

Then add it as a dependency to your target:

```swift
.target(
    name: "YourTarget",
    dependencies: ["ArraySwift"]
)
```

## Creating Arrays

### From Swift Arrays

```swift
import ArraySwift

// 1D array
let a = NDArray([1.0, 2.0, 3.0, 4.0])

// 2D array
let b = try NDArray([[1.0, 2.0, 3.0],
                     [4.0, 5.0, 6.0]])

// 3D array
let c = try NDArray([[[1.0, 2.0], [3.0, 4.0]],
                     [[5.0, 6.0], [7.0, 8.0]]])
```

### Factory Functions

```swift
// Zeros and ones
let zeros = try NDArray.zeros([3, 4])        // 3x4 array of zeros
let ones = try NDArray.ones([2, 2])          // 2x2 array of ones
let filled = try NDArray.full([3], value: 5) // [5, 5, 5]

// Sequences
let range = try NDArray.arange(start: 0, stop: 10, step: 2)  // [0, 2, 4, 6, 8]
let linear = try NDArray.linspace(start: 0, stop: 1, num: 5) // [0, 0.25, 0.5, 0.75, 1]

// Identity matrix
let eye = try NDArray.eye(3)  // 3x3 identity

// Random
let uniform = try NDArray.random([2, 3])  // Uniform [0, 1)
let normal = try NDArray.randn([2, 3])    // Standard normal
```

## Array Properties

```swift
let arr = try NDArray([[1.0, 2.0, 3.0],
                       [4.0, 5.0, 6.0]])

arr.shape   // [2, 3]
arr.ndim    // 2
arr.size    // 6
arr.strides // [3, 1]
arr.dtype   // .float64
```

## Element Access

```swift
var arr = try NDArray([[1.0, 2.0, 3.0],
                       [4.0, 5.0, 6.0]])

// Single element
let val = try arr[0, 1]  // 2.0
try arr.set(9, at: 0, 1) // arr is now [[1, 9, 3], [4, 5, 6]]

// A single index counts through all elements, and negative ones start at the end
let last = try arr[-1]   // 6.0
try arr.set(0, at: -1)   // arr is now [[1, 9, 3], [4, 5, 0]]

// Row and column slices
let row = try arr[row: 0]     // [1, 9, 3]
let col = try arr[col: 1]     // [9, 5]

// Range slicing
let sub = try arr[0..<2, 1..<3]  // [[9, 3], [5, 0]]
```

A comparison gives an array of truth values, which selects elements as a mask:

```swift
let isLarge = try arr.greater(3)  // [[false, true, false], [true, true, false]]
try arr[mask: isLarge]            // [9, 4, 5]
```

Elements are written with a method and not with `arr[0, 1] = 9`, because Swift does not allow a subscript that can be assigned to to throw. Use ``NDArray/setComplex(at:re:im:)-(Int...,_,_)`` to write a complex element.

## Arithmetic Operations

```swift
let a = NDArray([1.0, 2.0, 3.0])
let b = NDArray([4.0, 5.0, 6.0])

// Element-wise operations
let sum = try a + b      // [5, 7, 9]
let diff = try a - b     // [-3, -3, -3]
let prod = try a * b     // [4, 10, 18]
let quot = try a / b     // [0.25, 0.4, 0.5]

// Scalar operations
let scaled = try a * 2.0 // [2, 4, 6]
let shifted = try a + 1  // [2, 3, 4]

// In-place operations
var c = NDArray([1.0, 2.0, 3.0])
try c += b  // c is now [5, 7, 9]

// Whole numbers stay whole until they meet a decimal one
let counts = try NDArray(shape: [3], int64Data: [1, 2, 3])
try counts + 1    // [2, 3, 4], .int64
try counts + 1.0  // [2.0, 3.0, 4.0], .float64
try counts / 2    // [0.5, 1.0, 1.5], .float64

// Comparisons are methods, because == compares two whole arrays
try a.less(b)     // [true, true, true]
try a.equal(2)    // [false, true, false]
```

## Errors

Anything you can get wrong throws an ``NDArrayError``: shapes that do not match, an axis or index that does not exist, or a dtype the function has no meaning for. ArraySwift does not stop the program for such a mistake, and does not return an empty or invented result.

Operators throw too. Write `try` once at the left of an expression, and it covers every operation to its right:

```swift
func standardized(_ x: NDArray) throws -> NDArray {
    try (x - x.mean()) / x.std()
}
```

Catch the error where you can do something about it:

```swift
do {
    let sum = try NDArray.ones([2, 3]) + NDArray.ones([4])
    print(sum)
} catch let error as NDArrayError {
    print(error)  // Cannot broadcast shapes [[2, 3], [4]]
}
```

What throws is what raises an exception in NumPy. Where NumPy only warns, ArraySwift returns the same value and does not throw: `log(-1)` is `NaN`, and `1 / 0` is infinity.

Properties such as ``NDArray/shape``, comparison with `==`, ``NDArray/flatten()``, ``NDArray/transpose()``, ``NDArray/T`` and the initializer that takes a `[Double]` cannot fail and need no `try`.

## Shape Manipulation

```swift
let arr = try NDArray.arange(start: 0, stop: 12)

// Reshape
let matrix = try arr.reshape([3, 4])

// Transpose
let transposed = matrix.transpose()
let T = matrix.T  // Shorthand

// Flatten
let flat = matrix.flatten()
```

## Reductions

```swift
let arr = try NDArray([[1.0, 2.0, 3.0],
                       [4.0, 5.0, 6.0]])

// Of the whole array: an array without dimensions. `item()` reads its number
try arr.sum().item()   // 21.0
try arr.mean().item()  // 3.5
try arr - arr.mean()   // [[-2.5, -1.5, -0.5], [0.5, 1.5, 2.5]]
try arr.min().item()   // 1.0
try arr.max().item()   // 6.0

// Along axis
try arr.sum(axis: 0)   // [5, 7, 9]  - sum columns
try arr.sum(axis: 1)   // [6, 15]    - sum rows
try arr.mean(axis: 0)  // [2.5, 3.5, 4.5]
```

## Mathematical Functions

```swift
let arr = NDArray([0.0, Double.pi/4, Double.pi/2])

// Trigonometric
let sines = try arr.sin()
let cosines = try arr.cos()

// Exponential and logarithmic
let exps = try arr.exp()
let logs = try NDArray([1.0, 10.0, 100.0]).log()

// Rounding
let vals = NDArray([1.2, 2.5, 3.8])
try vals.floor()  // [1, 2, 3]
try vals.ceil()   // [2, 3, 4]
try vals.round()  // [1, 2, 4]
```

## Linear Algebra

```swift
// Dot product (1D)
let a = NDArray([1.0, 2.0, 3.0])
let b = NDArray([4.0, 5.0, 6.0])
let dotProduct = try a.dot(b)  // 32.0

// Matrix multiplication
let A = try NDArray([[1.0, 2.0], [3.0, 4.0]])
let B = try NDArray([[5.0, 6.0], [7.0, 8.0]])
let C = try A.matmul(B)

// Cross product (3D)
let x = NDArray([1.0, 0.0, 0.0])
let y = NDArray([0.0, 1.0, 0.0])
let z = try x.cross(y)  // [0, 0, 1]
```

## Complex Numbers

ArraySwift supports complex numbers with split storage for optimal vDSP performance:

```swift
// Create complex array
let complex = try NDArray.complexArray(
    shape: [3],
    real: [1.0, 2.0, 3.0],
    imag: [4.0, 5.0, 6.0]
)

// Check type
complex.dtype      // .complex128
complex.isComplex  // true

// Access components
let re = complex.real  // [1, 2, 3]
let im = complex.imag  // [4, 5, 6]

// Complex arithmetic works automatically
let doubled = try complex * 2.0

// Complex-specific operations
let conjugate = try complex.conjugate()
let magnitude = try complex.abs()
let phase = try complex.angle()
```
