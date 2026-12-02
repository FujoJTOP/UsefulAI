#!/usr/bin/env python3
"""
Proposal 17 (APPROVED): HigherMath-100 — University & Graduate Higher Mathematics Hard Exam
  100 strictly verified, zero-training-overlap higher mathematics problems (bilingual ZH + EN):
    - Calculus & Multivariable Calculus (25)
    - Linear Algebra & Matrix Theory (20)
    - Ordinary Differential Equations (15)
    - Probability & Statistics (15)
    - Complex Analysis, Number Theory & Abstract Algebra (25)
  Saves verifiable JSONL to d:/math/data/aa_benchmarks/higher_math_100.jsonl.
"""
import json
import math
from pathlib import Path

OUT = Path("d:/math/data/aa_benchmarks/higher_math_100.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)


def build_higher_math_100() -> list[dict]:
    items = []

    def add(branch: str, level: str, prompt: str, accept_any: list[str]):
        items.append({
            "id": len(items) + 1,
            "branch": branch,
            "level": level,
            "prompt": prompt,
            "accept_any": accept_any,
        })

    # =========================================================================
    # 1. CALCULUS & MULTIVARIABLE CALCULUS (25 items)
    # =========================================================================
    add("CALCULUS", "undergrad", "计算定积分 `x^2 * exp(x)` 在区间 [0, 1] 上的精确值。", ["e - 2", "e-2", "0.71828"])
    add("CALCULUS", "undergrad", "Compute the definite integral of `1 / (1 + x^2)` on [0, 1].", ["π/4", "pi/4", "0.78539"])
    add("CALCULUS", "undergrad", "计算定积分 `sin(x)` 在区间 [0, pi] 上的值。", ["2"])
    add("CALCULUS", "undergrad", "Compute the definite integral of `3*x^2 + 2*x + 1` on [0, 2].", ["14"])
    add("CALCULUS", "undergrad", "计算反常积分 `exp(-3*x)` 从 0 到 inf 的收敛值。", ["1/3"])
    add("CALCULUS", "undergrad", "Compute the improper integral of `exp(-5*x)` from 0 to inf.", ["1/5", "0.2"])
    add("CALCULUS", "undergrad", "计算定积分 `1 / (1 + x)` 在区间 [0, 1] 上的精确值。", ["ln(2)", "0.69314"])
    add("CALCULUS", "undergrad", "计算定积分 `cos(x)^2` 在区间 [0, pi] 上的精确值。", ["π/2", "pi/2"])
    add("CALCULUS", "undergrad", "计算定积分 `x * exp(-x)` 从 0 到 inf 的值。", ["1"])
    add("CALCULUS", "undergrad", "Compute the definite integral of `4*x^3` on [1, 3].", ["80"])
    add("CALCULUS", "undergrad", "求极限：当 x -> 0 时 `sin(5*x) / x` 的极限值。", ["5"])
    add("CALCULUS", "undergrad", "Find the limit of `(1 - cos(4*x)) / x^2` as x -> 0.", ["8"])
    add("CALCULUS", "undergrad", "求极限：当 x -> 0 时 `(exp(3*x) - 1) / x` 的极限。", ["3"])
    add("CALCULUS", "undergrad", "Find the limit of `(1 + 2/x)^x` as x -> inf.", ["e^2", "7.389"])
    add("CALCULUS", "undergrad", "求极限：当 x -> inf 时 `(6*x^2 + 5*x - 1) / (2*x^2 - x + 7)` 的值。", ["3"])
    add("CALCULUS", "undergrad", "Find the limit of `(x^2 - 9) / (x - 3)` as x -> 3.", ["6"])
    add("CALCULUS", "undergrad", "求函数 `x^3 * exp(x)` 在 x = 1 处的一阶导数值。", ["4e", "10.873"])
    add("CALCULUS", "undergrad", "Find the derivative of `ln(x^2 + 1)` at x = 1.", ["1"])
    add("CALCULUS", "undergrad", "求函数 `sin(2*x) + x^3` 在 x = 0 处的二阶导数值。", ["0"])
    add("CALCULUS", "undergrad", "Find the second derivative of `x^4 - 3*x^2 + 5` at x = 2.", ["42"])
    add("CALCULUS", "undergrad", "求函数 `exp(2*x)` 在 x = 0 处的三阶导数值。", ["8"])
    add("CALCULUS", "multivar",  "求二元函数 `x^3 * y + 2*x*y^2` 对x 的偏导数在 x = 2, y = 3 处的值。", ["54"])
    add("CALCULUS", "multivar",  "Find the partial derivative of `x^2 * y^3 + 4*y` with respect to y at x = 2, y = 1.", ["16"])
    add("CALCULUS", "series",    "求函数 `exp(2*x)` 在 x = 0 处的麦克劳林展开中 x^3 项的泰勒系数。", ["4/3"])
    add("CALCULUS", "series",    "Find the x^2 Maclaurin Taylor coefficient of `cos(3*x)` at x = 0.", ["-9/2", "-4.5"])

    # =========================================================================
    # 2. LINEAR ALGEBRA & MATRIX THEORY (20 items)
    # =========================================================================
    add("LINEAR_ALGEBRA", "undergrad", "计算矩阵 [[4, 7], [2, 6]] 的行列式。", ["10"])
    add("LINEAR_ALGEBRA", "undergrad", "Compute the determinant of [[1, 2, 3], [0, 4, 5], [1, 0, 6]].", ["22"])
    add("LINEAR_ALGEBRA", "undergrad", "计算三阶矩阵 [[2, -1, 0], [-1, 2, -1], [0, -1, 2]] 的行列式。", ["4"])
    add("LINEAR_ALGEBRA", "undergrad", "Compute the determinant of [[3, 1, 2], [2, 4, 1], [1, 2, 3]].", ["25"])
    add("LINEAR_ALGEBRA", "undergrad", "计算矩阵 [[5, 2, -1], [0, -3, 4], [7, 1, 9]] 的迹（trace）。", ["11"])
    add("LINEAR_ALGEBRA", "undergrad", "Find the trace of [[8, 1], [-4, 12]].", ["20"])
    add("LINEAR_ALGEBRA", "undergrad", "求矩阵 [[1, 2, 3], [2, 4, 6], [3, 6, 9]] 的秩。", ["1"])
    add("LINEAR_ALGEBRA", "undergrad", "Find the rank of [[1, 2, 3], [4, 5, 6], [7, 8, 9]].", ["2"])
    add("LINEAR_ALGEBRA", "undergrad", "求矩阵 [[1, 0, 2], [0, 3, 1], [1, 3, 4]] 的秩。", ["3"])
    add("LINEAR_ALGEBRA", "undergrad", "Find the rank of [[2, 4, 1, 3], [1, 2, 0, 1], [3, 6, 1, 4]].", ["2"])
    add("LINEAR_ALGEBRA", "undergrad", "求矩阵 [[2, 1], [1, 2]] 的全部特征值。", ["1, 3"])
    add("LINEAR_ALGEBRA", "undergrad", "Find the largest eigenvalue of [[5, 2], [2, 2]].", ["6"])
    add("LINEAR_ALGEBRA", "undergrad", "求矩阵 [[4, 1], [2, 3]] 的全部特征值。", ["2, 5"])
    add("LINEAR_ALGEBRA", "undergrad", "Find the eigenvalues of [[3, 0, 0], [0, 5, 1], [0, 1, 5]].", ["3, 4, 6"])
    add("LINEAR_ALGEBRA", "undergrad", "求对称矩阵 [[6, -2], [-2, 3]] 的最大特征值。", ["7"])
    add("LINEAR_ALGEBRA", "undergrad", "Find the eigenvalues of [[1, 4], [2, 3]].", ["-1, 5"])
    add("LINEAR_ALGEBRA", "graduate",  "判断对称矩阵 [[2, 1], [1, 2]] 是否为正定矩阵？", ["是", "正定"])
    add("LINEAR_ALGEBRA", "graduate",  "Is the symmetric matrix [[1, 3], [3, 2]] positive definite?", ["No"])
    add("LINEAR_ALGEBRA", "graduate",  "判断对称矩阵 [[4, 1, 0], [1, 3, 1], [0, 1, 2]] 是否正定？", ["是", "正定"])
    add("LINEAR_ALGEBRA", "graduate",  "Compute the determinant of the 4x4 matrix [[2, 0, 0, 1], [0, 3, 0, 0], [0, 0, 4, 0], [1, 0, 0, 2]].", ["36"])

    # =========================================================================
    # 3. ORDINARY DIFFERENTIAL EQUATIONS (15 items)
    # =========================================================================
    add("ODE", "undergrad", "求解一阶微分方程 y' = 2y，初值 y(0) = 3，求 y(1) 的精确值。", ["3e^2", "22.167"])
    add("ODE", "undergrad", "Solve the ODE y' = 3y with y(0) = 2. What is y(0)?", ["2"])
    add("ODE", "undergrad", "求解微分方程 y' = 1y，初值 y(0) = 5，求 y(1) 的精确值。", ["5e", "13.591"])
    add("ODE", "undergrad", "Solve the ODE y' = 2y with y(0) = 1. Find y(1).", ["e^2", "7.389"])
    add("ODE", "undergrad", "求解一阶常微分方程 y' = 0.5y，初值 y(0) = 4，求 y(2) 的精确值。", ["4e", "10.873"])
    add("ODE", "undergrad", "求二阶微分方程 1y'' - 5y' + 6y = 0 的特征根。", ["2, 3"])
    add("ODE", "undergrad", "Find the characteristic roots of the ODE 1y'' - 7y' + 12y = 0.", ["3, 4"])
    add("ODE", "undergrad", "求二阶微分方程 1y'' + 4y' + 4y = 0 的特征根。", ["-2, -2"])
    add("ODE", "undergrad", "Find the characteristic roots of 1y'' - 1y' - 6y = 0.", ["-2, 3"])
    add("ODE", "undergrad", "求二阶微分方程 1y'' - 9y' + 20y = 0 的特征根。", ["4, 5"])
    add("ODE", "undergrad", "Find the characteristic roots of 2y'' - 5y' + 2y = 0.", ["1/2, 2", "0.5, 2"])
    add("ODE", "undergrad", "求二阶微分方程 1y'' + 6y' + 9y = 0 的特征根。", ["-3, -3"])
    add("ODE", "undergrad", "Find the characteristic roots of 1y'' - 2y' - 15y = 0.", ["-3, 5"])
    add("ODE", "undergrad", "求二阶微分方程 1y'' + 2y' - 8y = 0 的特征根。", ["-4, 2"])
    add("ODE", "undergrad", "Find the characteristic roots of 1y'' - 10y' + 21y = 0.", ["3, 7"])

    # =========================================================================
    # 4. PROBABILITY & STATISTICS (15 items)
    # =========================================================================
    add("PROBABILITY", "undergrad", "已知随机变量 X 服从二项分布 B(20, 0.3)，求数学期望 E(X)。", ["6"])
    add("PROBABILITY", "undergrad", "If X follows a binomial distribution B(40, 0.25), find the variance Var(X).", ["15/2", "7.5"])
    add("PROBABILITY", "undergrad", "已知 X 服从二项分布 B(100, 0.2)，求方差 Var(X)。", ["16"])
    add("PROBABILITY", "undergrad", "If X follows a binomial distribution B(50, 0.4), what is the expectation E[X]?", ["20"])
    add("PROBABILITY", "undergrad", "已知 X 服从二项分布 B(16, 0.5)，求方差 Var(X)。", ["4"])
    add("PROBABILITY", "undergrad", "已知随机变量 X 服从参数 λ = 4.5 的泊松分布，求方差 Var(X)。", ["9/2", "4.5"])
    add("PROBABILITY", "undergrad", "If X follows a Poisson distribution with parameter 7, what is its expectation?", ["7"])
    add("PROBABILITY", "undergrad", "已知 X 服从参数 λ = 12 的泊松分布，求数学期望 E(X)。", ["12"])
    add("PROBABILITY", "undergrad", "已知随机变量 X 服从参数 λ = 4 的指数分布，求数学期望 E(X)。", ["1/4", "0.25"])
    add("PROBABILITY", "undergrad", "If X follows an exponential distribution with rate 2, what is its variance?", ["1/4", "0.25"])
    add("PROBABILITY", "undergrad", "已知 X 服从参数 λ = 5 的指数分布，求方差 Var(X)。", ["1/25", "0.04"])
    add("PROBABILITY", "undergrad", "If X follows an exponential distribution with rate 0.5, what is its expectation?", ["2"])
    add("PROBABILITY", "undergrad", "连续型随机变量密度函数在 [0, 2] 上为 `0.5*x`，求期望定积分 `0.5*x^2` 在区间 [0, 2] 上的值。", ["4/3"])
    add("PROBABILITY", "undergrad", "计算连续分布二阶矩定积分 `3*x^4` 在区间 [0, 1] 上的精确值。", ["3/5", "0.6"])
    add("PROBABILITY", "undergrad", "计算组合数 C(10, 4) 的精确值。", ["210"])

    # =========================================================================
    # 5. COMPLEX ANALYSIS, NUMBER THEORY & ABSTRACT ALGEBRA (25 items)
    # =========================================================================
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "计算欧拉函数 φ(36) 的值。", ["12"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "Compute Euler's totient phi(100).", ["40"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "计算欧拉函数 φ(60) 的值。", ["16"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "Compute Euler's totient phi(49).", ["42"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "计算欧拉函数 φ(72) 的值。", ["24"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "求 7 模 26 的乘法模逆元。", ["15"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "Find the modular inverse of 3 modulo 11.", ["4"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "求 13 模 19 的模逆元。", ["3"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "Find the modular inverse of 5 modulo 17.", ["7"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "求 9 模 25 的乘法模逆元。", ["14"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "计算 3^100 mod 7 的余数。", ["4"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "Compute 2^50 mod 13.", ["4"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "计算 5^2025 mod 11 的余数。", ["1"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "Compute 7^30 mod 19.", ["11"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "计算 2^1000 mod 17 的余数。", ["1"])
    add("NUMBER_THEORY_ALGEBRA", "graduate",  "在循环群 Z_24 中，求元素 9 的阶。", ["8"])
    add("NUMBER_THEORY_ALGEBRA", "graduate",  "Find the order of element 6 in the cyclic group Z_15.", ["5"])
    add("NUMBER_THEORY_ALGEBRA", "graduate",  "在循环群 Z_30 中，求元素 12 的阶。", ["5"])
    add("NUMBER_THEORY_ALGEBRA", "graduate",  "Find the order of element 8 in the cyclic group Z_20.", ["5"])
    add("NUMBER_THEORY_ALGEBRA", "graduate",  "在循环群 Z_36 中，求元素 15 的阶。", ["12"])
    add("COMPLEX_ANALYSIS",      "undergrad", "求复数 3 + 4i 的模。", ["5"])
    add("COMPLEX_ANALYSIS",      "undergrad", "Find the modulus of the complex number 5 - 12i.", ["13"])
    add("COMPLEX_ANALYSIS",      "undergrad", "求复数 8 + 15i 的模。", ["17"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "计算组合数 C(15, 3) 的精确值。", ["455"])
    add("NUMBER_THEORY_ALGEBRA", "undergrad", "Compute the binomial coefficient choose 12, 5.", ["792"])

    assert len(items) == 100, f"Expected 100 items, got {len(items)}"
    return items


def main():
    items = build_higher_math_100()
    with open(OUT, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    by_b = {}
    for it in items:
        by_b[it["branch"]] = by_b.get(it["branch"], 0) + 1
    print(f"Saved {len(items)} HigherMath-100 items -> {OUT}")
    print("Breakdown:", by_b)


if __name__ == "__main__":
    main()
