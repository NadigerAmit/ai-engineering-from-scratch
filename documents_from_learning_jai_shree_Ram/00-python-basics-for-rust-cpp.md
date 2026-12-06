# Python Basics for Rust / C++ Programmers

**Purpose:** learn just enough Python to read and run the AI course code (`vectors.py`, NumPy, PyTorch).
**Run snippets with:** `/home/amit/OmAiStudy/AiFromScratch/.venv/bin/python`

---

## 1. The big differences from Rust / C++

| Topic | Rust / C++ | Python |
|-------|------------|--------|
| Types | Static, checked at compile time | Dynamic, checked at run time (you can add type hints, optional) |
| Variables | `let x: i32 = 5;` / `int x = 5;` | `x = 5` (no declaration keyword) |
| Blocks | `{ }` braces | Indentation (4 spaces) |
| Semicolons | Required | Not used |
| Memory | You manage it (C++) or the borrow checker does (Rust) | Garbage collected |
| Compile step | Yes | Runs directly (`python file.py`) |
| Errors | Compile errors | Exceptions at run time |

**Key mindset:** the code runs line by line. Mistakes show up when that line runs, not earlier.

---

## 2. Variables and numbers

```python
x = 5          # int, type inferred
y = 3.14       # float
name = "AI"    # str
ok = True      # bool (capitalised)
print(x + 2, y * 2, name.upper())
```

Operators you will see in the course:

| Operator | Meaning | Example | Result |
|----------|---------|---------|--------|
| `/` | float division | `7 / 2` | `3.5` |
| `//` | integer division | `7 // 2` | `3` |
| `%` | remainder | `7 % 2` | `1` |
| `**` | power | `2 ** 10` | `1024` |

There are no `++` or `--` operators. Write `i += 1`.

---

## 3. Lists (like `Vec<T>` / `std::vector<T>`)

```python
a = [1, 2, 3]
a.append(4)        # [1, 2, 3, 4]
print(a[0])        # 1  (indexing starts at 0)
print(a[-1])       # 4  (negative index counts from the end)
print(a[1:3])      # [2, 3]  (slice: start included, end excluded)
print(len(a))      # 4
```

Lists can hold mixed types, but numeric code uses one type. That is why NumPy arrays exist (see section 9).

---

## 4. Dictionaries (like `HashMap`)

```python
person = {"name": "Asha", "year": 2026}
print(person["name"])            # Asha
print(person.get("age", "none")) # none (safe lookup, no error)
person["age"] = 30               # add a key
```

---

## 5. Functions

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

print(dot([1, 2, 3], [4, 5, 6]))  # 32
```

- `def` defines a function. There is no return type to write.
- Default values work like C++ default arguments: `def f(x, scale=1.0)`.

---

## 6. Loops and comprehensions

```python
for i in range(4):          # 0, 1, 2, 3
    print(i)

squares = [i * i for i in range(4)]   # [0, 1, 4, 9]
evens = [i for i in range(6) if i % 2 == 0]   # [0, 2, 4]
```

A list comprehension is a one-line `for` loop that builds a list. You will see it everywhere in the course.

`zip(a, b)` pairs items from two lists by position. This is how `dot` works:

```python
list(zip([1, 2, 3], [4, 5, 6]))   # [(1, 4), (2, 5), (3, 6)]
```

---

## 7. Conditionals

```python
if x > 0:
    print("positive")
elif x == 0:
    print("zero")
else:
    print("negative")
```

Use `and`, `or`, `not` instead of `&&`, `||`, `!`.

---

## 8. Classes (like C++ / Rust structs with methods)

```python
class Vector:
    def __init__(self, components):   # constructor
        self.components = list(components)

    def dot(self, other):             # method; self is like `this` in C++
        return sum(a * b for a, b in zip(self.components, other.components))

v = Vector([1, 2, 3])
print(v.dot(Vector([4, 5, 6])))   # 32
```

- `__init__` is the constructor. `self` must be the first parameter of every method.
- `__repr__` controls how an object prints. `vectors.py` uses it to show `Vector([...])`.

---

## 9. Modules and imports

```python
import math
print(math.sqrt(20))             # 4.47...

from math import degrees
print(degrees(3.14159))          # ~180.0
```

Install third-party packages with `uv pip install <name>` into the venv (we already installed `numpy` and `matplotlib`).

---

## 10. NumPy: arrays for fast maths

Plain lists are slow for big numbers. NumPy arrays do the same maths in one step:

```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(np.dot(a, b))    # 32
print(a @ b)           # 32  (@ is matrix multiply)
print(a * 2)           # [2 4 6]  (applies to every element)
```

Rule: `vectors.py` is pure Python so you can see every step. Later lessons switch to NumPy for speed.

---

## 11. Errors and debugging

```python
try:
    value = [1, 2][5]
except IndexError as e:
    print("caught:", e)
```

Use `print()` to inspect values while learning. Later, use the debugger in VS Code.

---

## 12. Quick mapping for your background

| You write in Rust / C++ | Python equivalent |
|-------------------------|-------------------|
| `for (int i = 0; i < n; i++)` | `for i in range(n):` |
| `std::vector<double>` | `list` or `np.ndarray` |
| `std::map<K, V>` | `dict` |
| `struct` + methods | `class` |
| `Option<T>` / `nullptr` | `None` |
| `Result<T, E>` / exceptions | `try` / `except` |
| `println!` / `std::cout` | `print()` |
| `Cargo.toml` / `CMakeLists.txt` | `pyproject.toml` / `requirements.txt` |
| `cargo run` / compile and run | `python file.py` |

---

## 13. Practice before the next lesson

1. Write a function `norm(v)` that returns the length of a list of numbers.
2. Use a list comprehension to build `[1², 2², ..., 5²]`.
3. Create a `class Point` with `x`, `y` and a method `distance_to_origin()`.

Expected results: `norm([3, 4]) = 5.0`, the squares list is `[1, 4, 9, 16, 25]`.
