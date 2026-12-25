# ArraySwift

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg?style=flat)](LICENSE)
[![GitHub Release](https://img.shields.io/github/v/release/ChrisGVE/ArraySwift?style=flat&logo=github)](https://github.com/ChrisGVE/ArraySwift/releases)
[![CI](https://github.com/ChrisGVE/ArraySwift/actions/workflows/ci.yml/badge.svg)](https://github.com/ChrisGVE/ArraySwift/actions/workflows/ci.yml)
[![SPM Compatible](https://img.shields.io/badge/SPM-Compatible-brightgreen.svg?style=flat&logo=swift&logoColor=white)](https://swift.org/package-manager/)
[![Swift 5.9+](https://img.shields.io/badge/Swift-5.9+-F05138.svg?style=flat&logo=swift&logoColor=white)](https://swift.org)
[![Platforms](https://img.shields.io/badge/Platforms-iOS%2015+%20|%20macOS%2012+-007AFF.svg?style=flat&logo=apple&logoColor=white)](https://developer.apple.com)
[![Documentation](https://img.shields.io/badge/Documentation-DocC-blue.svg?style=flat&logo=readthedocs&logoColor=white)](https://swiftpackageindex.com/ChrisGVE/ArraySwift/documentation)

N-dimensional array library for Swift with NumPy-inspired API and Accelerate optimization.

## Overview

ArraySwift provides a powerful `NDArray` type for numerical computing in Swift. Designed with a familiar NumPy-style API, it leverages Apple's Accelerate framework for high-performance SIMD operations.

### Key Features

- **NumPy-inspired API** - Function names and behaviors mirror NumPy for a familiar experience
- **vDSP acceleration** - Leverages Apple's Accelerate framework for optimized vector operations
- **Complex number support** - First-class `complex128` dtype with split real/imaginary storage for optimal vDSP vectorization
- **Comprehensive operations** - Array creation, manipulation, math functions, arithmetic, reductions, and linear algebra
- **Errors instead of crashes** - Wrong shapes, axes, indices and dtypes throw an `NDArrayError`; one `try` covers a whole formula
- **Pure Swift** - No external dependencies except Darwin/Accelerate

## Installation

Add ArraySwift to your Swift package:

```swift
dependencies: [
    .package(url: "https://github.com/ChrisGVE/ArraySwift.git", from: "0.2.0")
]
```

Then add it as a dependency to your target:

```swift
.target(
    name: "YourTarget",
    dependencies: ["ArraySwift"]
)
```

## Quick Start

```swift
import ArraySwift

// Create arrays
let a = try NDArray.arange(start: 0, stop: 6).reshape([2, 3])
let b = try NDArray.ones([2, 3])

// Element-wise operations: one `try` in front covers the whole formula
let c = try (a + b) * 2.0 - a.sqrt() / 3.0

// Elements
var d = a
let first = try d[0, 1]       // Read
try d.set(5, at: 0, 1)        // Write

// Reductions
let total = try a.sum().item()     // Sum of all elements, as a Double
let rowMeans = try a.mean(axis: 1) // Mean along rows

// Linear algebra
let matrix = try NDArray([[1.0, 2.0], [3.0, 4.0]])
let vector = NDArray([1.0, 0.0])
let result = try matrix.dot(vector)

// Complex numbers
let complex = try NDArray.complexArray(
    shape: [2],
    real: [1.0, 2.0],
    imag: [3.0, 4.0]
)
let magnitude = try complex.abs()
```

### Errors

A mistake such as adding arrays whose shapes do not match throws an `NDArrayError`, where NumPy raises an exception. It does not stop the program. Write `try` once, in front of the whole expression, not in front of each operation:

```swift
func standardized(_ x: NDArray) throws -> NDArray {
    try (x - x.mean()) / x.std()
}

do {
    let sum = try NDArray.ones([2, 3]) + NDArray.ones([4])
    print(sum)
} catch let error as NDArrayError {
    print(error)  // Cannot broadcast shapes [[2, 3], [4]]
}
```

Where NumPy only warns, as for `log(-1)` or a division by zero, ArraySwift returns the same `NaN` or infinity and does not throw.

## Module Overview

| Module | Purpose |
|--------|--------|
| `NDArray` | Core N-dimensional array type with shape, dtype, and data storage |
| Creation | `zeros`, `ones`, `full`, `eye`, `arange`, `linspace`, `logspace`, `geomspace`, `random`, `randn`, `meshgrid` |
| Manipulation | `reshape` (with -1 inference), `transpose`/`.T`, `flatten`, `concatenate`, `stack`, `split`, `flip`, `roll` |
| Math | `sin`, `cos`, `tan`, `exp`, `log`, `log2`, `log10`, `sqrt`, `abs`, `power`, `arcsin`, `arccos`, `arctan` (all with complex support) |
| Arithmetic | Element-wise `+`, `-`, `*`, `/`, broadcasting (real and complex), compound assignment |
| Reductions | `sum`, `mean`, `min`, `max`, `std`, `variance`, `prod`, `cumsum`, `cumprod`, `diff` (with `axis` and `keepdims`) |
| Linear Algebra | `dot`, `matmul`, `cross`, `inner`, `outer` (with complex support) |
| Comparison | `equal`, `less`, `greater`, `where`, logical operations, `allclose` (all complex-aware) |

## Data Types

| Type | Description |
|------|-------------|
| `float64` | 64-bit floating point (default) |
| `complex128` | Complex numbers with 64-bit real and imaginary parts |
| `int64` | Whole numbers, exact in 64 bits |
| `bool` | Truth values, such as the result of a comparison |
| `date` | Moments in time, in seconds |

Results have the dtype that NumPy gives them. A number without a decimal point keeps whole numbers whole:

```swift
let counts = try NDArray(shape: [3], int64Data: [1, 2, 3])
try counts + 1            // [2, 3, 4], int64
try counts + 0.5          // [1.5, 2.5, 3.5], float64
try counts.greater(1)     // [false, true, true], bool
```

Complex arrays use split storage (separate real/imag arrays) for optimal vDSP vectorization performance.

## Examples

### Array Creation

```swift
// From Swift arrays
let arr1D = NDArray([1.0, 2.0, 3.0])
let arr2D = try NDArray([[1.0, 2.0], [3.0, 4.0]])

// Factory functions
let zeros = try NDArray.zeros([3, 4])
let ones = try NDArray.ones([2, 2])
let eye = try NDArray.eye(3)
let range = try NDArray.arange(start: 0, stop: 10, step: 2)
let linear = try NDArray.linspace(start: 0, stop: 1, num: 5)
```

### Shape Manipulation

```swift
let arr = try NDArray.arange(start: 0, stop: 12)
let matrix = try arr.reshape([3, -1])  // Infer columns: [3, 4]
let transposed = matrix.T              // Transpose shorthand
let flat = matrix.flatten()
```

### Reductions

```swift
let arr = try NDArray([[1.0, 2.0, 3.0],
                       [4.0, 5.0, 6.0]])

try arr.sum().item()                 // 21.0, as a Double
try arr / arr.max()                  // Scaled to a largest value of 1
try arr.sum(axis: 0)                 // [5, 7, 9]
try arr.sum(axis: 1, keepdims: true) // [[6], [15]] (shape [2,1])
try arr.mean(axis: -1)               // Negative axis: [2, 5]
try arr.cumsum(axis: 1)              // Cumulative sum along columns

// Tolerance comparison
let a = NDArray([1.0, 2.0, 3.0])
let b = NDArray([1.0, 2.0, 3.0 + 1e-9])
try NDArray.allclose(a, b)           // true
```

### Linear Algebra

```swift
// Dot product
let a = NDArray([1.0, 2.0, 3.0])
let b = NDArray([4.0, 5.0, 6.0])
let dot = try a.dot(b)  // 32.0

// Matrix multiplication
let A = try NDArray([[1.0, 2.0], [3.0, 4.0]])
let B = try NDArray([[5.0, 6.0], [7.0, 8.0]])
let C = try A.matmul(B)

// Cross product
let x = NDArray([1.0, 0.0, 0.0])
let y = NDArray([0.0, 1.0, 0.0])
let z = try x.cross(y)  // [0, 0, 1]
```

### Complex Numbers

```swift
let complex = try NDArray.complexArray(
    shape: [3],
    real: [1.0, 2.0, 3.0],
    imag: [4.0, 5.0, 6.0]
)

complex.dtype             // .complex128
try complex.conjugate()   // Complex conjugate
try complex.abs()         // Magnitude
try complex.angle()       // Phase angle
complex.realPart()        // Extract real components
complex.imagPart()        // Extract imaginary components

// Complex broadcasting works
let scalar = try NDArray.complexArray(shape: [1], real: [2], imag: [0])
let scaled = try complex * scalar  // Element-wise with broadcasting

// Complex math functions
try complex.sin()         // Complex sine
try complex.log2()        // Complex log base 2
try complex.arcsin()      // Complex inverse sine

// Complex comparisons check both parts
let a = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])
let b = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 0])
try a.equal(b)            // [true, false] — second element differs in imag
```

### Reading and Writing Elements

```swift
var a = try NDArray.zeros([2, 3])

try a.set(5, at: 0, 1)     // Row 0, column 1
try a.set(7, at: -1)       // One index counts through all elements: the last one
try a[0, 1]                // 5.0
try a[row: 1]              // [0, 0, 7]
```

Writing is a method because a Swift subscript that can be assigned to cannot throw.

## Requirements

- Swift 5.9+
- iOS 15+ / macOS 12+
- Xcode 15+

## Related Libraries

ArraySwift is part of a suite of Swift scientific computing libraries:

- **NumericSwift** - Scientific computing (SciPy-inspired)
- **PlotSwift** - Data visualization

## License

ArraySwift is available under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
