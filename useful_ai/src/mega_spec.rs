//! Pure semantic specification & unit-test contracts for `UseQ-MegaBuild Ω` (12 Subsystems, 156 Functions).
//!
//! ZERO gold implementations and ZERO code-formula spoilers exist in this file!
//! Every single line of Python implementation assembled into `useful_mega_suite.py`
//! MUST be authored autonomously by Useful itself and pass its live Python unit tests.

#[derive(Clone, Debug)]
pub struct MegaFuncSpec {
    pub id: &'static str,
    pub subsystem: &'static str,
    pub fn_name: &'static str,
    pub level: u8,
    pub deps: &'static [&'static str],
    pub prompt: &'static str,
    pub signature: &'static str,
    pub test_asserts: &'static str,
}

pub fn build_mega_specs() -> Vec<MegaFuncSpec> {
    vec![
        // =====================================================================
        // M01_ScalarMath (14 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M01_01", subsystem: "M01_ScalarMath", fn_name: "clamp_val", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `clamp_val(x, lo, hi)`，将数值 x 限制在 [lo, hi] 区间内并返回。",
            signature: "def clamp_val(x, lo, hi):",
            test_asserts: "assert clamp_val(5, 0, 10) == 5\nassert clamp_val(-3, 0, 10) == 0\nassert clamp_val(15, 0, 10) == 10",
        },
        MegaFuncSpec {
            id: "M01_02", subsystem: "M01_ScalarMath", fn_name: "safe_div", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `safe_div(a, b)`，安全计算 a 除以 b，若 b 等于 0 返回 0.0。",
            signature: "def safe_div(a, b):",
            test_asserts: "assert abs(safe_div(10, 2) - 5.0) < 1e-6\nassert safe_div(7, 0) == 0.0\nassert abs(safe_div(-9, 3) - (-3.0)) < 1e-6",
        },
        MegaFuncSpec {
            id: "M01_03", subsystem: "M01_ScalarMath", fn_name: "lerp_val", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `lerp_val(a, b, t)`，计算 a 到 b 按权重 t 的线性插值结果。",
            signature: "def lerp_val(a, b, t):",
            test_asserts: "assert abs(lerp_val(0.0, 10.0, 0.25) - 2.5) < 1e-6\nassert abs(lerp_val(2.0, 6.0, 0.5) - 4.0) < 1e-6",
        },
        MegaFuncSpec {
            id: "M01_04", subsystem: "M01_ScalarMath", fn_name: "abs_diff", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `abs_diff(a, b)`，返回 a 与 b 之差的绝对值。",
            signature: "def abs_diff(a, b):",
            test_asserts: "assert abs_diff(10, 3) == 7\nassert abs_diff(3, 10) == 7\nassert abs_diff(-4, 5) == 9",
        },
        MegaFuncSpec {
            id: "M01_05", subsystem: "M01_ScalarMath", fn_name: "sign_val", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sign_val(x)`，正数返回 1，负数返回 -1，零返回 0。",
            signature: "def sign_val(x):",
            test_asserts: "assert sign_val(42) == 1\nassert sign_val(-7) == -1\nassert sign_val(0) == 0",
        },
        MegaFuncSpec {
            id: "M01_06", subsystem: "M01_ScalarMath", fn_name: "square_num", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `square_num(x)`，返回 x 的平方。",
            signature: "def square_num(x):",
            test_asserts: "assert square_num(5) == 25\nassert square_num(-3) == 9\nassert square_num(0) == 0",
        },
        MegaFuncSpec {
            id: "M01_07", subsystem: "M01_ScalarMath", fn_name: "cube_num", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `cube_num(x)`，返回 x 的立方。",
            signature: "def cube_num(x):",
            test_asserts: "assert cube_num(3) == 27\nassert cube_num(-2) == -8\nassert cube_num(0) == 0",
        },
        MegaFuncSpec {
            id: "M01_08", subsystem: "M01_ScalarMath", fn_name: "avg_three", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `avg_three(a, b, c)`，返回三个数的平均值。",
            signature: "def avg_three(a, b, c):",
            test_asserts: "assert abs(avg_three(3, 6, 9) - 6.0) < 1e-6\nassert abs(avg_three(0, 0, 3) - 1.0) < 1e-6",
        },
        MegaFuncSpec {
            id: "M01_09", subsystem: "M01_ScalarMath", fn_name: "min_of_three", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `min_of_three(a, b, c)`，返回三个数中的最小值。",
            signature: "def min_of_three(a, b, c):",
            test_asserts: "assert min_of_three(4, 1, 9) == 1\nassert min_of_three(-2, -8, 0) == -8",
        },
        MegaFuncSpec {
            id: "M01_10", subsystem: "M01_ScalarMath", fn_name: "is_odd_num", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `is_odd_num(n)`，判断整数 n 是否为奇数并返回布尔值。",
            signature: "def is_odd_num(n):",
            test_asserts: "assert is_odd_num(7) is True\nassert is_odd_num(4) is False\nassert is_odd_num(0) is False",
        },
        MegaFuncSpec {
            id: "M01_11", subsystem: "M01_ScalarMath", fn_name: "is_div_by", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `is_div_by(a, b)`，判断 b 非零且整数 a 能被 b 整除，返回布尔值。",
            signature: "def is_div_by(a, b):",
            test_asserts: "assert is_div_by(12, 3) is True\nassert is_div_by(10, 3) is False\nassert is_div_by(5, 0) is False",
        },
        MegaFuncSpec {
            id: "M01_12", subsystem: "M01_ScalarMath", fn_name: "factorial_val", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `factorial_val(n)`，计算非负整数 n 的阶乘。",
            signature: "def factorial_val(n):",
            test_asserts: "assert factorial_val(0) == 1\nassert factorial_val(1) == 1\nassert factorial_val(5) == 120",
        },
        MegaFuncSpec {
            id: "M01_13", subsystem: "M01_ScalarMath", fn_name: "sum_range_n", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sum_range_n(n)`，返回 1 到 n 的整数之和（n<=0 时返回 0）。",
            signature: "def sum_range_n(n):",
            test_asserts: "assert sum_range_n(5) == 15\nassert sum_range_n(0) == 0\nassert sum_range_n(-3) == 0",
        },
        MegaFuncSpec {
            id: "M01_14", subsystem: "M01_ScalarMath", fn_name: "gcd_val", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `gcd_val(a, b)`，返回两个非负整数的最大公约数。",
            signature: "def gcd_val(a, b):",
            test_asserts: "assert gcd_val(48, 18) == 6\nassert gcd_val(17, 13) == 1\nassert gcd_val(0, 9) == 9",
        },

        // =====================================================================
        // M02_FilterCount (14 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M02_01", subsystem: "M02_FilterCount", fn_name: "count_items", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `count_items(xs)`，返回列表 xs 的元素个数。",
            signature: "def count_items(xs):",
            test_asserts: "assert count_items([1, 2, 3]) == 3\nassert count_items([]) == 0",
        },
        MegaFuncSpec {
            id: "M02_02", subsystem: "M02_FilterCount", fn_name: "max_item", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `max_item(xs)`，返回非空列表 xs 中的最大值。",
            signature: "def max_item(xs):",
            test_asserts: "assert max_item([3, 9, 2]) == 9\nassert max_item([-5, -1]) == -1",
        },
        MegaFuncSpec {
            id: "M02_03", subsystem: "M02_FilterCount", fn_name: "min_item", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `min_item(xs)`，返回非空列表 xs 中的最小值。",
            signature: "def min_item(xs):",
            test_asserts: "assert min_item([3, 9, 2]) == 2\nassert min_item([-5, -1]) == -5",
        },
        MegaFuncSpec {
            id: "M02_04", subsystem: "M02_FilterCount", fn_name: "sum_positive", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sum_positive(xs)`，返回列表 xs 中所有正数之和。",
            signature: "def sum_positive(xs):",
            test_asserts: "assert sum_positive([-2, 3, 0, 5]) == 8\nassert sum_positive([-1, -4]) == 0",
        },
        MegaFuncSpec {
            id: "M02_05", subsystem: "M02_FilterCount", fn_name: "sum_negative", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sum_negative(xs)`，返回列表 xs 中所有负数之和。",
            signature: "def sum_negative(xs):",
            test_asserts: "assert sum_negative([-2, 3, -5, 0]) == -7\nassert sum_negative([1, 4]) == 0",
        },
        MegaFuncSpec {
            id: "M02_06", subsystem: "M02_FilterCount", fn_name: "sum_evens", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sum_evens(xs)`，返回列表 xs 中所有偶数之和。",
            signature: "def sum_evens(xs):",
            test_asserts: "assert sum_evens([1, 2, 3, 4, 6]) == 12\nassert sum_evens([1, 3, 5]) == 0",
        },
        MegaFuncSpec {
            id: "M02_07", subsystem: "M02_FilterCount", fn_name: "sum_odds", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sum_odds(xs)`，返回列表 xs 中所有奇数之和。",
            signature: "def sum_odds(xs):",
            test_asserts: "assert sum_odds([1, 2, 3, 4, 5]) == 9\nassert sum_odds([2, 4]) == 0",
        },
        MegaFuncSpec {
            id: "M02_08", subsystem: "M02_FilterCount", fn_name: "count_positives", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `count_positives(xs)`，统计列表 xs 中正数的个数。",
            signature: "def count_positives(xs):",
            test_asserts: "assert count_positives([-1, 0, 2, 5]) == 2\nassert count_positives([]) == 0",
        },
        MegaFuncSpec {
            id: "M02_09", subsystem: "M02_FilterCount", fn_name: "count_negatives", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `count_negatives(xs)`，统计列表 xs 中负数的个数。",
            signature: "def count_negatives(xs):",
            test_asserts: "assert count_negatives([-3, 0, -1, 4]) == 2\nassert count_negatives([1, 2]) == 0",
        },
        MegaFuncSpec {
            id: "M02_10", subsystem: "M02_FilterCount", fn_name: "count_zeros", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `count_zeros(xs)`，统计列表 xs 中等于 0 的元素个数。",
            signature: "def count_zeros(xs):",
            test_asserts: "assert count_zeros([0, 1, 0, 2, 0]) == 3\nassert count_zeros([1, 2]) == 0",
        },
        MegaFuncSpec {
            id: "M02_11", subsystem: "M02_FilterCount", fn_name: "keep_positives", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `keep_positives(xs)`，过滤出列表 xs 中的所有正数并返回新列表。",
            signature: "def keep_positives(xs):",
            test_asserts: "assert keep_positives([-2, 0, 3, 7]) == [3, 7]\nassert keep_positives([-1]) == []",
        },
        MegaFuncSpec {
            id: "M02_12", subsystem: "M02_FilterCount", fn_name: "keep_evens", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `keep_evens(xs)`，过滤出列表 xs 中的所有偶数并返回新列表。",
            signature: "def keep_evens(xs):",
            test_asserts: "assert keep_evens([1, 2, 3, 4, 6]) == [2, 4, 6]\nassert keep_evens([1, 3]) == []",
        },
        MegaFuncSpec {
            id: "M02_13", subsystem: "M02_FilterCount", fn_name: "keep_odds", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `keep_odds(xs)`，过滤出列表 xs 中的所有奇数并返回新列表。",
            signature: "def keep_odds(xs):",
            test_asserts: "assert keep_odds([1, 2, 3, 4, 5]) == [1, 3, 5]\nassert keep_odds([2, 4]) == []",
        },
        MegaFuncSpec {
            id: "M02_14", subsystem: "M02_FilterCount", fn_name: "keep_above", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `keep_above(xs, th)`，过滤出列表 xs 中大于 th 的所有元素并返回新列表。",
            signature: "def keep_above(xs, th):",
            test_asserts: "assert keep_above([1, 5, 3, 8], 3) == [5, 8]\nassert keep_above([1, 2], 5) == []",
        },

        // =====================================================================
        // M03_VecMath (14 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M03_01", subsystem: "M03_VecMath", fn_name: "vec_double", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `vec_double(xs)`，将列表 xs 中每个元素乘以 2 并返回新列表。",
            signature: "def vec_double(xs):",
            test_asserts: "assert vec_double([1, -2, 3]) == [2, -4, 6]\nassert vec_double([]) == []",
        },
        MegaFuncSpec {
            id: "M03_02", subsystem: "M03_VecMath", fn_name: "vec_scale", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `vec_scale(xs, s)`，将列表 xs 中每个元素乘以标量 s 并返回新列表。",
            signature: "def vec_scale(xs, s):",
            test_asserts: "assert vec_scale([1, -2, 3], 4) == [4, -8, 12]\nassert vec_scale([], 3) == []",
        },
        MegaFuncSpec {
            id: "M03_03", subsystem: "M03_VecMath", fn_name: "vec_shift", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `vec_shift(xs, k)`，将列表 xs 中每个元素加上 k 并返回新列表。",
            signature: "def vec_shift(xs, k):",
            test_asserts: "assert vec_shift([1, 2, 3], 5) == [6, 7, 8]\nassert vec_shift([], 2) == []",
        },
        MegaFuncSpec {
            id: "M03_04", subsystem: "M03_VecMath", fn_name: "vec_squares", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `vec_squares(xs)`，返回列表 xs 中每个元素平方组成的新列表。",
            signature: "def vec_squares(xs):",
            test_asserts: "assert vec_squares([1, -2, 3]) == [1, 4, 9]\nassert vec_squares([]) == []",
        },
        MegaFuncSpec {
            id: "M03_05", subsystem: "M03_VecMath", fn_name: "vec_abs", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `vec_abs(xs)`，返回列表 xs 中每个元素取绝对值后的新列表。",
            signature: "def vec_abs(xs):",
            test_asserts: "assert vec_abs([-3, 0, 4, -1]) == [3, 0, 4, 1]\nassert vec_abs([]) == []",
        },
        MegaFuncSpec {
            id: "M03_06", subsystem: "M03_VecMath", fn_name: "vec_relu", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `vec_relu(xs)`，将列表 xs 中的负数截断为 0、非负数不变并返回新列表。",
            signature: "def vec_relu(xs):",
            test_asserts: "assert vec_relu([-3, 0, 4, -1]) == [0, 0, 4, 0]\nassert vec_relu([]) == []",
        },
        MegaFuncSpec {
            id: "M03_07", subsystem: "M03_VecMath", fn_name: "vec_clamp", level: 2, deps: &["clamp_val"],
            prompt: "请写一个 Python 函数 `vec_clamp(xs, lo, hi)`，将列表 xs 每个元素限制在 [lo, hi] 区间（可调用已实现的 clamp_val）。",
            signature: "def vec_clamp(xs, lo, hi):",
            test_asserts: "assert vec_clamp([-2, 0, 5, 12], 0, 10) == [0, 0, 5, 10]\nassert vec_clamp([], 0, 1) == []",
        },
        MegaFuncSpec {
            id: "M03_08", subsystem: "M03_VecMath", fn_name: "l2_norm_sq", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `l2_norm_sq(xs)`，返回列表 xs 所有元素的平方和。",
            signature: "def l2_norm_sq(xs):",
            test_asserts: "assert l2_norm_sq([3, 4]) == 25\nassert l2_norm_sq([]) == 0",
        },
        MegaFuncSpec {
            id: "M03_09", subsystem: "M03_VecMath", fn_name: "l2_norm", level: 2, deps: &["l2_norm_sq"],
            prompt: "请写一个 Python 函数 `l2_norm(xs)`，返回向量 xs 的欧几里得 L2 范数（可使用 math.sqrt 与 l2_norm_sq）。",
            signature: "def l2_norm(xs):",
            test_asserts: "assert abs(l2_norm([3, 4]) - 5.0) < 1e-6\nassert l2_norm([]) == 0.0",
        },
        MegaFuncSpec {
            id: "M03_10", subsystem: "M03_VecMath", fn_name: "vec_add", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `vec_add(a, b)`，返回两个等长列表逐元素相加的新列表。",
            signature: "def vec_add(a, b):",
            test_asserts: "assert vec_add([1, 2, 3], [4, 5, 6]) == [5, 7, 9]\nassert vec_add([], []) == []",
        },
        MegaFuncSpec {
            id: "M03_11", subsystem: "M03_VecMath", fn_name: "vec_sub", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `vec_sub(a, b)`，返回两个等长列表逐元素相减的新列表。",
            signature: "def vec_sub(a, b):",
            test_asserts: "assert vec_sub([5, 7, 9], [1, 2, 3]) == [4, 5, 6]\nassert vec_sub([], []) == []",
        },
        MegaFuncSpec {
            id: "M03_12", subsystem: "M03_VecMath", fn_name: "vec_hadamard", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `vec_hadamard(a, b)`，返回两个等长列表逐元素相乘的新列表。",
            signature: "def vec_hadamard(a, b):",
            test_asserts: "assert vec_hadamard([2, 3, 4], [5, -1, 2]) == [10, -3, 8]\nassert vec_hadamard([], []) == []",
        },
        MegaFuncSpec {
            id: "M03_13", subsystem: "M03_VecMath", fn_name: "dot_product", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `dot_product(a, b)`，计算两个等长数值列表的点积（空列表返回 0）。",
            signature: "def dot_product(a, b):",
            test_asserts: "assert dot_product([1, 2, 3], [4, 5, 6]) == 32\nassert dot_product([], []) == 0",
        },
        MegaFuncSpec {
            id: "M03_14", subsystem: "M03_VecMath", fn_name: "cosine_sim", level: 3, deps: &["dot_product", "l2_norm", "safe_div"],
            prompt: "请写一个 Python 函数 `cosine_sim(a, b)`，计算两个向量的余弦相似度（零向量返回 0.0，可调用 dot_product、l2_norm 与 safe_div）。",
            signature: "def cosine_sim(a, b):",
            test_asserts: "assert abs(cosine_sim([1, 0], [1, 0]) - 1.0) < 1e-6\nassert cosine_sim([0, 0], [1, 2]) == 0.0",
        },

        // =====================================================================
        // M04_MatrixOps (12 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M04_01", subsystem: "M04_MatrixOps", fn_name: "mat_rows", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `mat_rows(m)`，返回二维矩阵 m 的行数。",
            signature: "def mat_rows(m):",
            test_asserts: "assert mat_rows([[1, 2], [3, 4]]) == 2\nassert mat_rows([]) == 0",
        },
        MegaFuncSpec {
            id: "M04_02", subsystem: "M04_MatrixOps", fn_name: "mat_cols", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `mat_cols(m)`，返回二维矩阵 m 的列数（空矩阵返回 0）。",
            signature: "def mat_cols(m):",
            test_asserts: "assert mat_cols([[1, 2, 3], [4, 5, 6]]) == 3\nassert mat_cols([]) == 0",
        },
        MegaFuncSpec {
            id: "M04_03", subsystem: "M04_MatrixOps", fn_name: "mat_shape", level: 2, deps: &["mat_rows", "mat_cols"],
            prompt: "请写一个 Python 函数 `mat_shape(m)`，返回二维矩阵 m 的 `(行数, 列数)` 元组（可调用 mat_rows 与 mat_cols）。",
            signature: "def mat_shape(m):",
            test_asserts: "assert mat_shape([[1, 2, 3], [4, 5, 6]]) == (2, 3)\nassert mat_shape([]) == (0, 0)",
        },
        MegaFuncSpec {
            id: "M04_04", subsystem: "M04_MatrixOps", fn_name: "mat_row_sums", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `mat_row_sums(m)`，返回二维矩阵 m 每一行元素之和组成的列表。",
            signature: "def mat_row_sums(m):",
            test_asserts: "assert mat_row_sums([[1, 2, 3], [4, 5, 6]]) == [6, 15]\nassert mat_row_sums([]) == []",
        },
        MegaFuncSpec {
            id: "M04_05", subsystem: "M04_MatrixOps", fn_name: "mat_total_sum", level: 2, deps: &["mat_row_sums"],
            prompt: "请写一个 Python 函数 `mat_total_sum(m)`，返回二维矩阵 m 全部元素之和（可调用 mat_row_sums）。",
            signature: "def mat_total_sum(m):",
            test_asserts: "assert mat_total_sum([[1, 2], [3, 4]]) == 10\nassert mat_total_sum([]) == 0",
        },
        MegaFuncSpec {
            id: "M04_06", subsystem: "M04_MatrixOps", fn_name: "mat_trace", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `mat_trace(m)`，返回方阵 m 主对角线元素之和（空矩阵返回 0）。",
            signature: "def mat_trace(m):",
            test_asserts: "assert mat_trace([[1, 2], [3, 4]]) == 5\nassert mat_trace([]) == 0",
        },
        MegaFuncSpec {
            id: "M04_07", subsystem: "M04_MatrixOps", fn_name: "mat_zeros", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `mat_zeros(rows, cols)`，返回 rows 行 cols 列、每行独立的全 0 二维矩阵。",
            signature: "def mat_zeros(rows, cols):",
            test_asserts: "z = mat_zeros(2, 3)\nassert z == [[0, 0, 0], [0, 0, 0]]\nz[0][0] = 9\nassert z[1][0] == 0",
        },
        MegaFuncSpec {
            id: "M04_08", subsystem: "M04_MatrixOps", fn_name: "mat_scale", level: 2, deps: &["vec_scale"],
            prompt: "请写一个 Python 函数 `mat_scale(m, s)`，将二维矩阵 m 每个元素乘以标量 s 并返回新矩阵（可调用 vec_scale）。",
            signature: "def mat_scale(m, s):",
            test_asserts: "assert mat_scale([[1, 2], [3, 4]], 2) == [[2, 4], [6, 8]]\nassert mat_scale([], 5) == []",
        },
        MegaFuncSpec {
            id: "M04_09", subsystem: "M04_MatrixOps", fn_name: "mat_vec_mul", level: 2, deps: &["dot_product"],
            prompt: "请写一个 Python 函数 `mat_vec_mul(m, v)`，计算矩阵 m 乘以向量 v 并返回结果列表（可调用 dot_product）。",
            signature: "def mat_vec_mul(m, v):",
            test_asserts: "assert mat_vec_mul([[1, 2], [3, 4]], [5, 6]) == [17, 39]\nassert mat_vec_mul([], [1, 2]) == []",
        },
        MegaFuncSpec {
            id: "M04_10", subsystem: "M04_MatrixOps", fn_name: "mat_add", level: 2, deps: &["vec_add"],
            prompt: "请写一个 Python 函数 `mat_add(a, b)`，计算两个同形状二维矩阵逐元素之和（可调用 vec_add）。",
            signature: "def mat_add(a, b):",
            test_asserts: "assert mat_add([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[6, 8], [10, 12]]\nassert mat_add([], []) == []",
        },
        MegaFuncSpec {
            id: "M04_11", subsystem: "M04_MatrixOps", fn_name: "mat_transpose", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `mat_transpose(m)`，返回二维矩阵 m 的转置矩阵（空矩阵返回空列表）。",
            signature: "def mat_transpose(m):",
            test_asserts: "assert mat_transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert mat_transpose([]) == []",
        },
        MegaFuncSpec {
            id: "M04_12", subsystem: "M04_MatrixOps", fn_name: "mat_mul", level: 3, deps: &["mat_transpose", "dot_product"],
            prompt: "请写一个 Python 函数 `mat_mul(a, b)`，计算二维矩阵 a 与 b 的矩阵乘法并返回结果矩阵（可调用 mat_transpose 与 dot_product）。",
            signature: "def mat_mul(a, b):",
            test_asserts: "assert mat_mul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]\nassert mat_mul([], []) == []",
        },

        // =====================================================================
        // M05_StatsML (14 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M05_01", subsystem: "M05_StatsML", fn_name: "mean_val", level: 1, deps: &["safe_div"],
            prompt: "请写一个 Python 函数 `mean_val(xs)`，返回列表 xs 的算术平均值（空列表返回 0.0，可调用 safe_div）。",
            signature: "def mean_val(xs):",
            test_asserts: "assert abs(mean_val([2, 4, 6]) - 4.0) < 1e-6\nassert mean_val([]) == 0.0",
        },
        MegaFuncSpec {
            id: "M05_02", subsystem: "M05_StatsML", fn_name: "range_span", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `range_span(xs)`，返回列表 xs 最大值与最小值之差（空列表返回 0）。",
            signature: "def range_span(xs):",
            test_asserts: "assert range_span([3, 1, 9, 4]) == 8\nassert range_span([]) == 0",
        },
        MegaFuncSpec {
            id: "M05_03", subsystem: "M05_StatsML", fn_name: "vec_l1_dist", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `vec_l1_dist(a, b)`，返回两个等长向量的曼哈顿 L1 距离。",
            signature: "def vec_l1_dist(a, b):",
            test_asserts: "assert vec_l1_dist([1, 2, 3], [4, 0, 3]) == 5\nassert vec_l1_dist([], []) == 0",
        },
        MegaFuncSpec {
            id: "M05_04", subsystem: "M05_StatsML", fn_name: "vec_l2_dist_sq", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `vec_l2_dist_sq(a, b)`，返回两个等长向量对应元素差的平方和。",
            signature: "def vec_l2_dist_sq(a, b):",
            test_asserts: "assert vec_l2_dist_sq([1, 2], [4, 6]) == 25\nassert vec_l2_dist_sq([], []) == 0",
        },
        MegaFuncSpec {
            id: "M05_05", subsystem: "M05_StatsML", fn_name: "mae_loss", level: 2, deps: &["vec_l1_dist", "safe_div"],
            prompt: "请写一个 Python 函数 `mae_loss(y_true, y_pred)`，计算平均绝对误差（空列表返回 0.0，可调用 vec_l1_dist 与 safe_div）。",
            signature: "def mae_loss(y_true, y_pred):",
            test_asserts: "assert abs(mae_loss([1, 2, 3], [2, 2, 5]) - 1.0) < 1e-6\nassert mae_loss([], []) == 0.0",
        },
        MegaFuncSpec {
            id: "M05_06", subsystem: "M05_StatsML", fn_name: "mse_loss", level: 2, deps: &["vec_l2_dist_sq", "safe_div"],
            prompt: "请写一个 Python 函数 `mse_loss(y_true, y_pred)`，计算均方误差（空列表返回 0.0，可调用 vec_l2_dist_sq 与 safe_div）。",
            signature: "def mse_loss(y_true, y_pred):",
            test_asserts: "assert abs(mse_loss([1, 2, 3], [1, 3, 5]) - (5.0 / 3.0)) < 1e-6\nassert mse_loss([], []) == 0.0",
        },
        MegaFuncSpec {
            id: "M05_07", subsystem: "M05_StatsML", fn_name: "rmse_loss", level: 2, deps: &["mse_loss"],
            prompt: "请写一个 Python 函数 `rmse_loss(y_true, y_pred)`，计算均方根误差（可调用 math.sqrt 与 mse_loss）。",
            signature: "def rmse_loss(y_true, y_pred):",
            test_asserts: "assert abs(rmse_loss([0, 0], [3, 4]) - math.sqrt(12.5)) < 1e-6\nassert rmse_loss([], []) == 0.0",
        },
        MegaFuncSpec {
            id: "M05_08", subsystem: "M05_StatsML", fn_name: "variance_val", level: 2, deps: &["mean_val", "safe_div"],
            prompt: "请写一个 Python 函数 `variance_val(xs)`，返回列表 xs 的总体方差（空列表返回 0.0，可调用 mean_val 与 safe_div）。",
            signature: "def variance_val(xs):",
            test_asserts: "assert abs(variance_val([2, 4, 4, 4, 5, 5, 7, 9]) - 4.0) < 1e-6\nassert variance_val([]) == 0.0",
        },
        MegaFuncSpec {
            id: "M05_09", subsystem: "M05_StatsML", fn_name: "stddev_val", level: 2, deps: &["variance_val"],
            prompt: "请写一个 Python 函数 `stddev_val(xs)`，返回列表 xs 的总体标准差（可调用 math.sqrt 与 variance_val）。",
            signature: "def stddev_val(xs):",
            test_asserts: "assert abs(stddev_val([2, 4, 4, 4, 5, 5, 7, 9]) - 2.0) < 1e-6\nassert stddev_val([]) == 0.0",
        },
        MegaFuncSpec {
            id: "M05_10", subsystem: "M05_StatsML", fn_name: "center_list", level: 2, deps: &["mean_val"],
            prompt: "请写一个 Python 函数 `center_list(xs)`，将列表 xs 每个元素减去其均值并返回新列表（可调用 mean_val）。",
            signature: "def center_list(xs):",
            test_asserts: "assert center_list([2, 4, 6]) == [-2.0, 0.0, 2.0]\nassert center_list([]) == []",
        },
        MegaFuncSpec {
            id: "M05_11", subsystem: "M05_StatsML", fn_name: "zscore_list", level: 3, deps: &["mean_val", "stddev_val", "safe_div"],
            prompt: "请写一个 Python 函数 `zscore_list(xs)`，对列表 xs 做 Z-score 标准化（标准差为 0 时全返回 0.0，可调用 mean_val、stddev_val 与 safe_div）。",
            signature: "def zscore_list(xs):",
            test_asserts: "z = zscore_list([10, 20, 30])\nassert abs(z[1]) < 1e-6 and z[0] < 0 and z[2] > 0\nassert zscore_list([4, 4]) == [0.0, 0.0]",
        },
        MegaFuncSpec {
            id: "M05_12", subsystem: "M05_StatsML", fn_name: "min_max_norm", level: 2, deps: &["range_span", "safe_div"],
            prompt: "请写一个 Python 函数 `min_max_norm(xs)`，将列表 xs 线性归一化到 [0.0, 1.0]（空列表返回空列表，全相等返回全 0.0，可调用 range_span 与 safe_div）。",
            signature: "def min_max_norm(xs):",
            test_asserts: "assert min_max_norm([0, 5, 10]) == [0.0, 0.5, 1.0]\nassert min_max_norm([3, 3]) == [0.0, 0.0]\nassert min_max_norm([]) == []",
        },
        MegaFuncSpec {
            id: "M05_13", subsystem: "M05_StatsML", fn_name: "median_val", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `median_val(xs)`，返回非空数值列表 xs 的中位数（不修改原列表）。",
            signature: "def median_val(xs):",
            test_asserts: "assert median_val([3, 1, 2]) == 2\nassert abs(median_val([4, 1, 3, 2]) - 2.5) < 1e-6",
        },
        MegaFuncSpec {
            id: "M05_14", subsystem: "M05_StatsML", fn_name: "vec_normalize", level: 3, deps: &["l2_norm", "safe_div"],
            prompt: "请写一个 Python 函数 `vec_normalize(xs)`，将向量 xs 单位化（零向量返回同长全 0.0，可调用 l2_norm 与 safe_div）。",
            signature: "def vec_normalize(xs):",
            test_asserts: "u = vec_normalize([3.0, 4.0])\nassert abs(u[0] - 0.6) < 1e-6 and abs(u[1] - 0.8) < 1e-6\nassert vec_normalize([0, 0]) == [0.0, 0.0]",
        },

        // =====================================================================
        // M06_TextNLP (14 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M06_01", subsystem: "M06_TextNLP", fn_name: "str_upper", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `str_upper(s)`，将字符串 s 全部转为大写。",
            signature: "def str_upper(s):",
            test_asserts: "assert str_upper('useful') == 'USEFUL'\nassert str_upper('') == ''",
        },
        MegaFuncSpec {
            id: "M06_02", subsystem: "M06_TextNLP", fn_name: "str_lower", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `str_lower(s)`，将字符串 s 全部转为小写。",
            signature: "def str_lower(s):",
            test_asserts: "assert str_lower('PyThOn') == 'python'\nassert str_lower('') == ''",
        },
        MegaFuncSpec {
            id: "M06_03", subsystem: "M06_TextNLP", fn_name: "is_mirror_str", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `is_mirror_str(s)`，判断字符串 s 正读反读是否相同并返回布尔值。",
            signature: "def is_mirror_str(s):",
            test_asserts: "assert is_mirror_str('level') is True\nassert is_mirror_str('rust') is False",
        },
        MegaFuncSpec {
            id: "M06_04", subsystem: "M06_TextNLP", fn_name: "prefix_three", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `prefix_three(s)`，返回字符串 s 的前 3 个字符。",
            signature: "def prefix_three(s):",
            test_asserts: "assert prefix_three('python') == 'pyt'\nassert prefix_three('hi') == 'hi'",
        },
        MegaFuncSpec {
            id: "M06_05", subsystem: "M06_TextNLP", fn_name: "suffix_two", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `suffix_two(s)`，返回字符串 s 的最后 2 个字符。",
            signature: "def suffix_two(s):",
            test_asserts: "assert suffix_two('useful') == 'ul'\nassert suffix_two('a') == 'a'",
        },
        MegaFuncSpec {
            id: "M06_06", subsystem: "M06_TextNLP", fn_name: "cut_before_hash", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `cut_before_hash(s)`，如果 s 包含 `#` 则返回其之前部分，否则返回原字符串。",
            signature: "def cut_before_hash(s):",
            test_asserts: "assert cut_before_hash('abc#def') == 'abc'\nassert cut_before_hash('clean') == 'clean'",
        },
        MegaFuncSpec {
            id: "M06_07", subsystem: "M06_TextNLP", fn_name: "cut_before_pipe", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `cut_before_pipe(s)`，如果 s 包含 `|` 则返回其之前部分，否则返回原字符串。",
            signature: "def cut_before_pipe(s):",
            test_asserts: "assert cut_before_pipe('left|right') == 'left'\nassert cut_before_pipe('plain') == 'plain'",
        },
        MegaFuncSpec {
            id: "M06_08", subsystem: "M06_TextNLP", fn_name: "normalize_ws", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `normalize_ws(s)`，去除首尾空白并将多余空白折叠为单个空格。",
            signature: "def normalize_ws(s):",
            test_asserts: "assert normalize_ws('  hello   world\\t ') == 'hello world'\nassert normalize_ws('  ') == ''",
        },
        MegaFuncSpec {
            id: "M06_09", subsystem: "M06_TextNLP", fn_name: "tokenize_words", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `tokenize_words(s)`，将字符串 s 转为小写并按空白切分成单词列表。",
            signature: "def tokenize_words(s):",
            test_asserts: "assert tokenize_words('Hello  World') == ['hello', 'world']\nassert tokenize_words('') == []",
        },
        MegaFuncSpec {
            id: "M06_10", subsystem: "M06_TextNLP", fn_name: "count_freq", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `count_freq(items)`，统计列表 items 中每个元素出现的次数并返回字典。",
            signature: "def count_freq(items):",
            test_asserts: "assert count_freq(['a', 'b', 'a']) == {'a': 2, 'b': 1}\nassert count_freq([]) == {}",
        },
        MegaFuncSpec {
            id: "M06_11", subsystem: "M06_TextNLP", fn_name: "word_freq", level: 2, deps: &["tokenize_words", "count_freq"],
            prompt: "请写一个 Python 函数 `word_freq(s)`，统计字符串 s 中各小写单词的词频字典（可调用 tokenize_words 与 count_freq）。",
            signature: "def word_freq(s):",
            test_asserts: "assert word_freq('AI ai rust AI') == {'ai': 3, 'rust': 1}\nassert word_freq('') == {}",
        },
        MegaFuncSpec {
            id: "M06_12", subsystem: "M06_TextNLP", fn_name: "reverse_words", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `reverse_words(s)`，将字符串 s 中的单词顺序反转并用单个空格连接返回。",
            signature: "def reverse_words(s):",
            test_asserts: "assert reverse_words('one two three') == 'three two one'\nassert reverse_words('') == ''",
        },
        MegaFuncSpec {
            id: "M06_13", subsystem: "M06_TextNLP", fn_name: "count_vowels", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `count_vowels(s)`，统计字符串 s 中英文字母元音（aeiou，不区分大小写）的总数。",
            signature: "def count_vowels(s):",
            test_asserts: "assert count_vowels('Useful AI') == 5\nassert count_vowels('rhythm') == 0",
        },
        MegaFuncSpec {
            id: "M06_14", subsystem: "M06_TextNLP", fn_name: "jaccard_sim", level: 2, deps: &["safe_div"],
            prompt: "请写一个 Python 函数 `jaccard_sim(a, b)`，计算两个序列去重集合的 Jaccard 相似度（均空返回 0.0，可调用 safe_div）。",
            signature: "def jaccard_sim(a, b):",
            test_asserts: "assert abs(jaccard_sim(['a', 'b', 'c'], ['b', 'c', 'd']) - 0.5) < 1e-6\nassert jaccard_sim([], []) == 0.0",
        },

        // =====================================================================
        // M07_ListOps (14 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M07_01", subsystem: "M07_ListOps", fn_name: "reverse_copy", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `reverse_copy(xs)`，返回列表 xs 的反转副本（不修改原列表）。",
            signature: "def reverse_copy(xs):",
            test_asserts: "a = [1, 2, 3]\nassert reverse_copy(a) == [3, 2, 1] and a == [1, 2, 3]",
        },
        MegaFuncSpec {
            id: "M07_02", subsystem: "M07_ListOps", fn_name: "take_first_n", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `take_first_n(xs, n)`，返回列表 xs 的前 n 个元素（n<=0 返回空列表）。",
            signature: "def take_first_n(xs, n):",
            test_asserts: "assert take_first_n([1, 2, 3, 4], 2) == [1, 2]\nassert take_first_n([1, 2], 0) == []",
        },
        MegaFuncSpec {
            id: "M07_03", subsystem: "M07_ListOps", fn_name: "drop_first_n", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `drop_first_n(xs, n)`，跳过列表 xs 前 n 个元素并返回剩余新列表。",
            signature: "def drop_first_n(xs, n):",
            test_asserts: "assert drop_first_n([1, 2, 3, 4], 2) == [3, 4]\nassert drop_first_n([1], 5) == []",
        },
        MegaFuncSpec {
            id: "M07_04", subsystem: "M07_ListOps", fn_name: "flatten_once", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `flatten_once(nested)`，将二维列表 nested 拍平一层为一维列表。",
            signature: "def flatten_once(nested):",
            test_asserts: "assert flatten_once([[1, 2], [], [3, 4]]) == [1, 2, 3, 4]\nassert flatten_once([]) == []",
        },
        MegaFuncSpec {
            id: "M07_05", subsystem: "M07_ListOps", fn_name: "unique_sorted", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `unique_sorted(xs)`，对列表 xs 去重并按升序返回新列表。",
            signature: "def unique_sorted(xs):",
            test_asserts: "assert unique_sorted([3, 1, 2, 3, 1]) == [1, 2, 3]\nassert unique_sorted([]) == []",
        },
        MegaFuncSpec {
            id: "M07_06", subsystem: "M07_ListOps", fn_name: "dedup_preserve", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `dedup_preserve(xs)`，对列表 xs 去重并保持首次出现的顺序。",
            signature: "def dedup_preserve(xs):",
            test_asserts: "assert dedup_preserve([3, 1, 3, 2, 1, 4]) == [3, 1, 2, 4]\nassert dedup_preserve([]) == []",
        },
        MegaFuncSpec {
            id: "M07_07", subsystem: "M07_ListOps", fn_name: "chunk_list", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `chunk_list(xs, size)`，按每块 size 个元素切分列表 xs（size<=0 返回空列表）。",
            signature: "def chunk_list(xs, size):",
            test_asserts: "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunk_list([1, 2], 0) == []",
        },
        MegaFuncSpec {
            id: "M07_08", subsystem: "M07_ListOps", fn_name: "rotate_left", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `rotate_left(xs, k)`，将列表 xs 循环左移 k 位并返回新列表（空列表返回空列表）。",
            signature: "def rotate_left(xs, k):",
            test_asserts: "assert rotate_left([1, 2, 3, 4, 5], 2) == [3, 4, 5, 1, 2]\nassert rotate_left([], 3) == []",
        },
        MegaFuncSpec {
            id: "M07_09", subsystem: "M07_ListOps", fn_name: "pair_diffs", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `pair_diffs(xs)`，返回列表 xs 相邻两元素的后减前差值列表。",
            signature: "def pair_diffs(xs):",
            test_asserts: "assert pair_diffs([2, 5, 4, 10]) == [3, -1, 6]\nassert pair_diffs([7]) == []",
        },
        MegaFuncSpec {
            id: "M07_10", subsystem: "M07_ListOps", fn_name: "prefix_sums", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `prefix_sums(xs)`，返回列表 xs 的累计前缀和列表。",
            signature: "def prefix_sums(xs):",
            test_asserts: "assert prefix_sums([1, 2, 3, 4]) == [1, 3, 6, 10]\nassert prefix_sums([]) == []",
        },
        MegaFuncSpec {
            id: "M07_11", subsystem: "M07_ListOps", fn_name: "window_sums", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `window_sums(xs, k)`，返回长度为 k 的滑动窗口元素之和列表（非法 k 返回空列表）。",
            signature: "def window_sums(xs, k):",
            test_asserts: "assert window_sums([1, 2, 3, 4, 5], 3) == [6, 9, 12]\nassert window_sums([1, 2], 3) == []",
        },
        MegaFuncSpec {
            id: "M07_12", subsystem: "M07_ListOps", fn_name: "find_duplicates", level: 2, deps: &["count_freq"],
            prompt: "请写一个 Python 函数 `find_duplicates(xs)`，返回列表中出现超过 1 次的元素升序列表（可调用 count_freq）。",
            signature: "def find_duplicates(xs):",
            test_asserts: "assert find_duplicates([4, 2, 4, 1, 2, 3, 4]) == [2, 4]\nassert find_duplicates([1, 2, 3]) == []",
        },
        MegaFuncSpec {
            id: "M07_13", subsystem: "M07_ListOps", fn_name: "ngram_list", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `ngram_list(tokens, n)`，返回滑动窗口长度为 n 的元组列表（非法 n 返回空列表）。",
            signature: "def ngram_list(tokens, n):",
            test_asserts: "assert ngram_list(['a', 'b', 'c', 'd'], 2) == [('a', 'b'), ('b', 'c'), ('c', 'd')]\nassert ngram_list(['a'], 2) == []",
        },
        MegaFuncSpec {
            id: "M07_14", subsystem: "M07_ListOps", fn_name: "prod_all", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `prod_all(xs)`，计算列表 xs 所有元素的乘积（空列表返回 1）。",
            signature: "def prod_all(xs):",
            test_asserts: "assert prod_all([2, 3, 4]) == 24\nassert prod_all([]) == 1",
        },

        // =====================================================================
        // M08_SortSearch (12 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M08_01", subsystem: "M08_SortSearch", fn_name: "sort_asc", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sort_asc(xs)`，返回列表 xs 升序排列的新列表。",
            signature: "def sort_asc(xs):",
            test_asserts: "assert sort_asc([3, 1, 2]) == [1, 2, 3]\nassert sort_asc([]) == []",
        },
        MegaFuncSpec {
            id: "M08_02", subsystem: "M08_SortSearch", fn_name: "sort_desc", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sort_desc(xs)`，返回列表 xs 降序排列的新列表。",
            signature: "def sort_desc(xs):",
            test_asserts: "assert sort_desc([3, 1, 2]) == [3, 2, 1]\nassert sort_desc([]) == []",
        },
        MegaFuncSpec {
            id: "M08_03", subsystem: "M08_SortSearch", fn_name: "is_sorted_asc", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `is_sorted_asc(xs)`，判断列表 xs 是否按非递减升序排列并返回布尔值。",
            signature: "def is_sorted_asc(xs):",
            test_asserts: "assert is_sorted_asc([1, 2, 2, 5]) is True\nassert is_sorted_asc([3, 1, 2]) is False",
        },
        MegaFuncSpec {
            id: "M08_04", subsystem: "M08_SortSearch", fn_name: "merge_sorted", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `merge_sorted(a, b)`，将两个列表合并并返回升序排列的新列表。",
            signature: "def merge_sorted(a, b):",
            test_asserts: "assert merge_sorted([1, 4, 6], [2, 3, 7]) == [1, 2, 3, 4, 6, 7]\nassert merge_sorted([], [1]) == [1]",
        },
        MegaFuncSpec {
            id: "M08_05", subsystem: "M08_SortSearch", fn_name: "kth_smallest", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kth_smallest(xs, k)`，返回列表 xs 排序后下标为 k 的第 k 小元素。",
            signature: "def kth_smallest(xs, k):",
            test_asserts: "assert kth_smallest([7, 1, 5, 3], 1) == 3\nassert kth_smallest([9, 2], 0) == 2",
        },
        MegaFuncSpec {
            id: "M08_06", subsystem: "M08_SortSearch", fn_name: "argmin_idx", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `argmin_idx(xs)`，返回列表 xs 最小元素的首次索引（空列表返回 -1）。",
            signature: "def argmin_idx(xs):",
            test_asserts: "assert argmin_idx([5, 2, 8, 2]) == 1\nassert argmin_idx([]) == -1",
        },
        MegaFuncSpec {
            id: "M08_07", subsystem: "M08_SortSearch", fn_name: "argmax_idx", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `argmax_idx(xs)`，返回列表 xs 最大元素的首次索引（空列表返回 -1）。",
            signature: "def argmax_idx(xs):",
            test_asserts: "assert argmax_idx([1, 9, 3, 9]) == 1\nassert argmax_idx([]) == -1",
        },
        MegaFuncSpec {
            id: "M08_08", subsystem: "M08_SortSearch", fn_name: "linear_search", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `linear_search(xs, target)`，查找 target 在列表 xs 中首次出现的索引，找不到返回 -1。",
            signature: "def linear_search(xs, target):",
            test_asserts: "assert linear_search([4, 2, 7], 7) == 2\nassert linear_search([4, 2], 9) == -1",
        },
        MegaFuncSpec {
            id: "M08_09", subsystem: "M08_SortSearch", fn_name: "binary_search", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `binary_search(xs, target)`，在升序列表 xs 中二分查找 target 并返回索引，找不到返回 -1。",
            signature: "def binary_search(xs, target):",
            test_asserts: "assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5, 7, 9], 4) == -1\nassert binary_search([], 1) == -1",
        },
        MegaFuncSpec {
            id: "M08_10", subsystem: "M08_SortSearch", fn_name: "lower_bound", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `lower_bound(xs, target)`，返回升序列表 xs 中第一个大于等于 target 的索引。",
            signature: "def lower_bound(xs, target):",
            test_asserts: "assert lower_bound([1, 2, 2, 5, 7], 2) == 1\nassert lower_bound([1, 3, 5], 6) == 3\nassert lower_bound([1, 3, 5], 0) == 0",
        },
        MegaFuncSpec {
            id: "M08_11", subsystem: "M08_SortSearch", fn_name: "second_largest", level: 2, deps: &["unique_sorted"],
            prompt: "请写一个 Python 函数 `second_largest(xs)`，返回列表去重后的第二大元素，不足两个不同元素返回 None（可调用 unique_sorted）。",
            signature: "def second_largest(xs):",
            test_asserts: "assert second_largest([4, 1, 7, 7, 3]) == 4\nassert second_largest([5, 5]) is None",
        },
        MegaFuncSpec {
            id: "M08_12", subsystem: "M08_SortSearch", fn_name: "top_k_words", level: 3, deps: &["word_freq"],
            prompt: "请写一个 Python 函数 `top_k_words(s, k)`，返回词频最高的前 k 个小写单词（同频按字典序升序，可调用 word_freq）。",
            signature: "def top_k_words(s, k):",
            test_asserts: "assert top_k_words('b a a c b a', 2) == ['a', 'b']\nassert top_k_words('dog cat', 2) == ['cat', 'dog']",
        },

        // =====================================================================
        // M09_CodecHash (12 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M09_01", subsystem: "M09_CodecHash", fn_name: "simple_checksum", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `simple_checksum(data)`，返回整数列表之和对 65536 取模的校验和。",
            signature: "def simple_checksum(data):",
            test_asserts: "assert simple_checksum([1, 2, 3]) == 6\nassert simple_checksum([65536, 5]) == 5",
        },
        MegaFuncSpec {
            id: "M09_02", subsystem: "M09_CodecHash", fn_name: "xor_bytes", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `xor_bytes(data, key)`，将列表中每个整数与低 8 位 key 按位异或并返回新列表。",
            signature: "def xor_bytes(data, key):",
            test_asserts: "assert xor_bytes([0, 255, 15], 15) == [15, 240, 0]\nassert xor_bytes(xor_bytes([10, 20], 99), 99) == [10, 20]",
        },
        MegaFuncSpec {
            id: "M09_03", subsystem: "M09_CodecHash", fn_name: "rle_decode", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `rle_decode(pairs)`，将 `(字符, 次数)` 元组列表解码拼接为原始字符串。",
            signature: "def rle_decode(pairs):",
            test_asserts: "assert rle_decode([('a', 3), ('b', 2), ('c', 1)]) == 'aaabbc'\nassert rle_decode([]) == ''",
        },
        MegaFuncSpec {
            id: "M09_04", subsystem: "M09_CodecHash", fn_name: "hex_encode_bytes", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `hex_encode_bytes(data)`，将 0..255 字节列表编码为两位小写十六进制拼接字符串。",
            signature: "def hex_encode_bytes(data):",
            test_asserts: "assert hex_encode_bytes([0, 15, 255]) == '000fff'\nassert hex_encode_bytes([]) == ''",
        },
        MegaFuncSpec {
            id: "M09_05", subsystem: "M09_CodecHash", fn_name: "hex_decode_bytes", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `hex_decode_bytes(hex_str)`，将偶数长度十六进制字符串解码为整数列表。",
            signature: "def hex_decode_bytes(hex_str):",
            test_asserts: "assert hex_decode_bytes('000fff') == [0, 15, 255]\nassert hex_decode_bytes('') == []",
        },
        MegaFuncSpec {
            id: "M09_06", subsystem: "M09_CodecHash", fn_name: "ascii_codes", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `ascii_codes(s)`，返回字符串 s 每个字符的 ASCII 整数编码列表。",
            signature: "def ascii_codes(s):",
            test_asserts: "assert ascii_codes('AB') == [65, 66]\nassert ascii_codes('') == []",
        },
        MegaFuncSpec {
            id: "M09_07", subsystem: "M09_CodecHash", fn_name: "from_ascii_codes", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `from_ascii_codes(nums)`，将 ASCII 编码整数列表还原为字符串。",
            signature: "def from_ascii_codes(nums):",
            test_asserts: "assert from_ascii_codes([65, 66]) == 'AB'\nassert from_ascii_codes([]) == ''",
        },
        MegaFuncSpec {
            id: "M09_08", subsystem: "M09_CodecHash", fn_name: "caesar_shift_char", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `caesar_shift_char(ch, shift)`，将小写字母 a 到 z 循环右移 shift 位，非小写字母原样返回。",
            signature: "def caesar_shift_char(ch, shift):",
            test_asserts: "assert caesar_shift_char('a', 3) == 'd'\nassert caesar_shift_char('z', 2) == 'b'\nassert caesar_shift_char('!', 5) == '!'",
        },
        MegaFuncSpec {
            id: "M09_09", subsystem: "M09_CodecHash", fn_name: "caesar_encode", level: 2, deps: &["caesar_shift_char"],
            prompt: "请写一个 Python 函数 `caesar_encode(s, shift)`，对字符串 s 中每个字符执行凯撒位移加密（可调用 caesar_shift_char）。",
            signature: "def caesar_encode(s, shift):",
            test_asserts: "assert caesar_encode('abc xyz!', 3) == 'def abc!'\nassert caesar_encode('', 5) == ''",
        },
        MegaFuncSpec {
            id: "M09_10", subsystem: "M09_CodecHash", fn_name: "caesar_decode", level: 2, deps: &["caesar_encode"],
            prompt: "请写一个 Python 函数 `caesar_decode(s, shift)`，解密凯撒密文并返回原字符串（可调用 caesar_encode）。",
            signature: "def caesar_decode(s, shift):",
            test_asserts: "assert caesar_decode('def abc!', 3) == 'abc xyz!'",
        },
        MegaFuncSpec {
            id: "M09_11", subsystem: "M09_CodecHash", fn_name: "rle_encode", level: 3, deps: &[],
            prompt: "请写一个 Python 函数 `rle_encode(s)`，对字符串 s 做游程压缩，返回 `(字符, 连续出现次数)` 元组列表。",
            signature: "def rle_encode(s):",
            test_asserts: "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle_encode('') == []",
        },
        MegaFuncSpec {
            id: "M09_12", subsystem: "M09_CodecHash", fn_name: "fnv1a_hash32", level: 3, deps: &[],
            prompt: "请写一个 Python 函数 `fnv1a_hash32(s)`，计算字符串 UTF-8 字节的 32 位 FNV-1a 哈希（初值 2166136261，质数 16777619）。",
            signature: "def fnv1a_hash32(s):",
            test_asserts: "assert fnv1a_hash32('') == 2166136261\nassert fnv1a_hash32('a') == 3826002220",
        },

        // =====================================================================
        // M10_MiniKVDB (12 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M10_01", subsystem: "M10_MiniKVDB", fn_name: "kv_create", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kv_create()`，创建一个空字典表示内存键值库并返回。",
            signature: "def kv_create():",
            test_asserts: "db = kv_create()\nassert isinstance(db, dict) and len(db) == 0",
        },
        MegaFuncSpec {
            id: "M10_02", subsystem: "M10_MiniKVDB", fn_name: "kv_put", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kv_put(db, key, val)`，向字典 db 写入键值对 key -> val 并返回 db。",
            signature: "def kv_put(db, key, val):",
            test_asserts: "db = {}\nassert kv_put(db, 'k1', 10)['k1'] == 10",
        },
        MegaFuncSpec {
            id: "M10_03", subsystem: "M10_MiniKVDB", fn_name: "kv_get", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kv_get(db, key, default)`，读取字典 db 中 key 的值，不存在则返回 default。",
            signature: "def kv_get(db, key, default):",
            test_asserts: "assert kv_get({'a': 1}, 'a', 0) == 1\nassert kv_get({'a': 1}, 'b', -1) == -1",
        },
        MegaFuncSpec {
            id: "M10_04", subsystem: "M10_MiniKVDB", fn_name: "kv_has", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kv_has(db, key)`，判断字典 db 中是否存在键 key 并返回布尔值。",
            signature: "def kv_has(db, key):",
            test_asserts: "assert kv_has({'a': 1}, 'a') is True\nassert kv_has({'a': 1}, 'b') is False",
        },
        MegaFuncSpec {
            id: "M10_05", subsystem: "M10_MiniKVDB", fn_name: "kv_count", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kv_count(db)`，返回键值库 db 的键数量。",
            signature: "def kv_count(db):",
            test_asserts: "assert kv_count({'a': 1, 'b': 2}) == 2\nassert kv_count({}) == 0",
        },
        MegaFuncSpec {
            id: "M10_06", subsystem: "M10_MiniKVDB", fn_name: "kv_keys_sorted", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kv_keys_sorted(db)`，返回字典 db 所有键升序排列的列表。",
            signature: "def kv_keys_sorted(db):",
            test_asserts: "assert kv_keys_sorted({'c': 3, 'a': 1, 'b': 2}) == ['a', 'b', 'c']\nassert kv_keys_sorted({}) == []",
        },
        MegaFuncSpec {
            id: "M10_07", subsystem: "M10_MiniKVDB", fn_name: "kv_delete", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kv_delete(db, key)`，若 key 在 db 中则删除并返回 True，否则返回 False。",
            signature: "def kv_delete(db, key):",
            test_asserts: "db = {'a': 1}\nassert kv_delete(db, 'a') is True and 'a' not in db\nassert kv_delete(db, 'a') is False",
        },
        MegaFuncSpec {
            id: "M10_08", subsystem: "M10_MiniKVDB", fn_name: "kv_values_sum", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `kv_values_sum(db)`，返回字典 db 所有数值值的总和。",
            signature: "def kv_values_sum(db):",
            test_asserts: "assert kv_values_sum({'a': 10, 'b': 25}) == 35\nassert kv_values_sum({}) == 0",
        },
        MegaFuncSpec {
            id: "M10_09", subsystem: "M10_MiniKVDB", fn_name: "kv_merge", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `kv_merge(db_a, db_b)`，合并两个字典并返回新字典（冲突键以 db_b 覆盖，不改原字典）。",
            signature: "def kv_merge(db_a, db_b):",
            test_asserts: "a = {'x': 1, 'y': 2}\nb = {'y': 9, 'z': 3}\nassert kv_merge(a, b) == {'x': 1, 'y': 9, 'z': 3} and a['y'] == 2",
        },
        MegaFuncSpec {
            id: "M10_10", subsystem: "M10_MiniKVDB", fn_name: "kv_filter_gt", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `kv_filter_gt(db, th)`，筛选字典 db 中值严格大于 th 的条目并返回新字典。",
            signature: "def kv_filter_gt(db, th):",
            test_asserts: "assert kv_filter_gt({'a': 1, 'b': 5, 'c': 8}, 3) == {'b': 5, 'c': 8}",
        },
        MegaFuncSpec {
            id: "M10_11", subsystem: "M10_MiniKVDB", fn_name: "kv_query_prefix", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `kv_query_prefix(db, prefix)`，返回所有以 prefix 开头的 `(键, 值)` 升序元组列表。",
            signature: "def kv_query_prefix(db, prefix):",
            test_asserts: "assert kv_query_prefix({'u:2': 20, 'u:1': 10, 'p:1': 5}, 'u:') == [('u:1', 10), ('u:2', 20)]",
        },
        MegaFuncSpec {
            id: "M10_12", subsystem: "M10_MiniKVDB", fn_name: "kv_batch_put", level: 2, deps: &["kv_put"],
            prompt: "请写一个 Python 函数 `kv_batch_put(db, pairs)`，批量写入 `(键, 值)` 列表到 db 并返回 db（可调用 kv_put）。",
            signature: "def kv_batch_put(db, pairs):",
            test_asserts: "db = {}\nassert kv_batch_put(db, [('a', 1), ('b', 2)]) == {'a': 1, 'b': 2}",
        },

        // =====================================================================
        // M11_SignalGraph (12 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M11_01", subsystem: "M11_SignalGraph", fn_name: "sigmoid_val", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `sigmoid_val(x)`，使用 math.exp 计算逻辑斯蒂 Sigmoid 函数值。",
            signature: "def sigmoid_val(x):",
            test_asserts: "assert abs(sigmoid_val(0.0) - 0.5) < 1e-6\nassert sigmoid_val(5.0) > 0.99",
        },
        MegaFuncSpec {
            id: "M11_02", subsystem: "M11_SignalGraph", fn_name: "poly_eval", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `poly_eval(coeffs, x)`，按升幂系数列表计算多项式在 x 处的值。",
            signature: "def poly_eval(coeffs, x):",
            test_asserts: "assert poly_eval([1, 2, 3], 2) == 17\nassert poly_eval([], 5) == 0",
        },
        MegaFuncSpec {
            id: "M11_03", subsystem: "M11_SignalGraph", fn_name: "poly_deriv", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `poly_deriv(coeffs)`，返回升幂多项式的一阶导数系数列表。",
            signature: "def poly_deriv(coeffs):",
            test_asserts: "assert poly_deriv([5, 2, 3, 4]) == [2, 6, 12]\nassert poly_deriv([7]) == []",
        },
        MegaFuncSpec {
            id: "M11_04", subsystem: "M11_SignalGraph", fn_name: "moving_avg", level: 2, deps: &["window_sums"],
            prompt: "请写一个 Python 函数 `moving_avg(xs, k)`，计算窗口长度为 k 的滑动均值列表（非法 k 返回空列表，可调用 window_sums）。",
            signature: "def moving_avg(xs, k):",
            test_asserts: "assert moving_avg([2, 4, 6, 8], 2) == [3.0, 5.0, 7.0]\nassert moving_avg([1, 2], 3) == []",
        },
        MegaFuncSpec {
            id: "M11_05", subsystem: "M11_SignalGraph", fn_name: "softmax_list", level: 3, deps: &[],
            prompt: "请写一个 Python 函数 `softmax_list(xs)`，使用 math.exp 计算数值稳定的 Softmax 概率列表（空列表返回空列表）。",
            signature: "def softmax_list(xs):",
            test_asserts: "p = softmax_list([1.0, 1.0])\nassert abs(p[0] - 0.5) < 1e-6 and abs(sum(p) - 1.0) < 1e-6\nassert softmax_list([]) == []",
        },
        MegaFuncSpec {
            id: "M11_06", subsystem: "M11_SignalGraph", fn_name: "graph_create", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `graph_create()`，创建一个空的有向图邻接字典并返回。",
            signature: "def graph_create():",
            test_asserts: "g = graph_create()\nassert isinstance(g, dict) and len(g) == 0",
        },
        MegaFuncSpec {
            id: "M11_07", subsystem: "M11_SignalGraph", fn_name: "graph_neighbors", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `graph_neighbors(g, u)`，返回图 g 中节点 u 的出边邻居列表（不存在返回空列表）。",
            signature: "def graph_neighbors(g, u):",
            test_asserts: "assert graph_neighbors({'A': ['B', 'C']}, 'A') == ['B', 'C']\nassert graph_neighbors({}, 'Z') == []",
        },
        MegaFuncSpec {
            id: "M11_08", subsystem: "M11_SignalGraph", fn_name: "graph_out_degree", level: 2, deps: &["graph_neighbors"],
            prompt: "请写一个 Python 函数 `graph_out_degree(g, u)`，返回图 g 中节点 u 的出度（可调用 graph_neighbors）。",
            signature: "def graph_out_degree(g, u):",
            test_asserts: "assert graph_out_degree({'A': ['B', 'C']}, 'A') == 2\nassert graph_out_degree({}, 'X') == 0",
        },
        MegaFuncSpec {
            id: "M11_09", subsystem: "M11_SignalGraph", fn_name: "graph_add_edge", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `graph_add_edge(g, u, v)`，向邻接表 g 添加不重复的有向边 u -> v（确保 u、v 都在字典中）并返回 g。",
            signature: "def graph_add_edge(g, u, v):",
            test_asserts: "g = {}\ngraph_add_edge(g, 'A', 'B')\ngraph_add_edge(g, 'A', 'B')\nassert g['A'] == ['B'] and 'B' in g",
        },
        MegaFuncSpec {
            id: "M11_10", subsystem: "M11_SignalGraph", fn_name: "build_adj_list", level: 2, deps: &["graph_create", "graph_add_edge"],
            prompt: "请写一个 Python 函数 `build_adj_list(edges)`，根据 `(u, v)` 边列表构造有向图邻接表（可调用 graph_create 与 graph_add_edge）。",
            signature: "def build_adj_list(edges):",
            test_asserts: "g = build_adj_list([('A', 'B'), ('A', 'C'), ('B', 'D')])\nassert g['A'] == ['B', 'C'] and g['D'] == []",
        },
        MegaFuncSpec {
            id: "M11_11", subsystem: "M11_SignalGraph", fn_name: "graph_in_degrees", level: 3, deps: &[],
            prompt: "请写一个 Python 函数 `graph_in_degrees(g)`，统计并返回有向图 g 中每个节点的入度字典。",
            signature: "def graph_in_degrees(g):",
            test_asserts: "assert graph_in_degrees({'A': ['B', 'C'], 'B': ['C'], 'C': []}) == {'A': 0, 'B': 1, 'C': 2}",
        },
        MegaFuncSpec {
            id: "M11_12", subsystem: "M11_SignalGraph", fn_name: "bfs_order", level: 3, deps: &[],
            prompt: "请写一个 Python 函数 `bfs_order(g, start)`，从 start 出发对有向图 g 做广度优先遍历并返回访问顺序列表。",
            signature: "def bfs_order(g, start):",
            test_asserts: "g = {'A': ['B', 'C'], 'B': ['D'], 'C': ['D'], 'D': []}\nassert bfs_order(g, 'A') == ['A', 'B', 'C', 'D']",
        },

        // =====================================================================
        // M12_TaskPipeline (12 functions)
        // =====================================================================
        MegaFuncSpec {
            id: "M12_01", subsystem: "M12_TaskPipeline", fn_name: "make_task", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `make_task(tid, priority, duration, done)`，返回包含键 id、priority、duration、done 的任务字典。",
            signature: "def make_task(tid, priority, duration, done):",
            test_asserts: "assert make_task('T1', 5, 10, False) == {'id': 'T1', 'priority': 5, 'duration': 10, 'done': False}",
        },
        MegaFuncSpec {
            id: "M12_02", subsystem: "M12_TaskPipeline", fn_name: "task_is_pending", level: 1, deps: &[],
            prompt: "请写一个 Python 函数 `task_is_pending(task)`，判断任务的 done 字段是否为 False 并返回布尔值。",
            signature: "def task_is_pending(task):",
            test_asserts: "assert task_is_pending({'done': False}) is True\nassert task_is_pending({'done': True}) is False",
        },
        MegaFuncSpec {
            id: "M12_03", subsystem: "M12_TaskPipeline", fn_name: "filter_pending_tasks", level: 2, deps: &["task_is_pending"],
            prompt: "请写一个 Python 函数 `filter_pending_tasks(tasks)`，筛选出所有未完成任务列表（可调用 task_is_pending）。",
            signature: "def filter_pending_tasks(tasks):",
            test_asserts: "ts = [{'id': 'A', 'done': False}, {'id': 'B', 'done': True}]\nassert [t['id'] for t in filter_pending_tasks(ts)] == ['A']",
        },
        MegaFuncSpec {
            id: "M12_04", subsystem: "M12_TaskPipeline", fn_name: "compute_makespan", level: 2, deps: &["filter_pending_tasks"],
            prompt: "请写一个 Python 函数 `compute_makespan(tasks)`，返回所有未完成任务的 duration 耗时总和（可调用 filter_pending_tasks）。",
            signature: "def compute_makespan(tasks):",
            test_asserts: "ts = [{'duration': 4, 'done': False}, {'duration': 9, 'done': True}, {'duration': 6, 'done': False}]\nassert compute_makespan(ts) == 10",
        },
        MegaFuncSpec {
            id: "M12_05", subsystem: "M12_TaskPipeline", fn_name: "count_pending_tasks", level: 2, deps: &["filter_pending_tasks"],
            prompt: "请写一个 Python 函数 `count_pending_tasks(tasks)`，返回未完成任务的数量（可调用 filter_pending_tasks）。",
            signature: "def count_pending_tasks(tasks):",
            test_asserts: "ts = [{'done': False}, {'done': True}, {'done': False}]\nassert count_pending_tasks(ts) == 2",
        },
        MegaFuncSpec {
            id: "M12_06", subsystem: "M12_TaskPipeline", fn_name: "schedule_priority", level: 2, deps: &["filter_pending_tasks"],
            prompt: "请写一个 Python 函数 `schedule_priority(tasks)`，筛选未完成任务并按优先级降序、耗时升序、id 升序排序返回。",
            signature: "def schedule_priority(tasks):",
            test_asserts: "ts = [{'id': 'B', 'priority': 2, 'duration': 5, 'done': False}, {'id': 'A', 'priority': 5, 'duration': 8, 'done': False}, {'id': 'C', 'priority': 5, 'duration': 3, 'done': False}]\nassert [t['id'] for t in schedule_priority(ts)] == ['C', 'A', 'B']",
        },
        MegaFuncSpec {
            id: "M12_07", subsystem: "M12_TaskPipeline", fn_name: "top_n_by_field", level: 2, deps: &[],
            prompt: "请写一个 Python 函数 `top_n_by_field(items, field, n)`，按字典中 field 字段降序返回前 n 项。",
            signature: "def top_n_by_field(items, field, n):",
            test_asserts: "r = top_n_by_field([{'id': 1, 's': 10}, {'id': 2, 's': 30}, {'id': 3, 's': 20}], 's', 2)\nassert [x['id'] for x in r] == [2, 3]",
        },
        MegaFuncSpec {
            id: "M12_08", subsystem: "M12_TaskPipeline", fn_name: "pipeline_vec_report", level: 3, deps: &["dot_product", "cosine_sim", "vec_l1_dist"],
            prompt: "请写一个 Python 函数 `pipeline_vec_report(a, b)`，调用 dot_product、cosine_sim、vec_l1_dist 返回键为 dot、cos、l1 的结果字典。",
            signature: "def pipeline_vec_report(a, b):",
            test_asserts: "rep = pipeline_vec_report([3, 4], [3, 4])\nassert rep['dot'] == 25 and abs(rep['cos'] - 1.0) < 1e-6 and rep['l1'] == 0",
        },
        MegaFuncSpec {
            id: "M12_09", subsystem: "M12_TaskPipeline", fn_name: "pipeline_stats_report", level: 3, deps: &["mean_val", "stddev_val", "range_span"],
            prompt: "请写一个 Python 函数 `pipeline_stats_report(xs)`，调用 mean_val、stddev_val、range_span 返回键为 mean、std、span 的统计字典。",
            signature: "def pipeline_stats_report(xs):",
            test_asserts: "st = pipeline_stats_report([2, 4, 6])\nassert abs(st['mean'] - 4.0) < 1e-6 and st['span'] == 4",
        },
        MegaFuncSpec {
            id: "M12_10", subsystem: "M12_TaskPipeline", fn_name: "pipeline_text_summary", level: 3, deps: &["tokenize_words", "word_freq"],
            prompt: "请写一个 Python 函数 `pipeline_text_summary(text)`，调用 tokenize_words 与 word_freq 返回键为 words（总词数）和 unique（去重词数）的字典。",
            signature: "def pipeline_text_summary(text):",
            test_asserts: "s = pipeline_text_summary('rust ai ai python ai')\nassert s['words'] == 5 and s['unique'] == 3",
        },
        MegaFuncSpec {
            id: "M12_11", subsystem: "M12_TaskPipeline", fn_name: "pipeline_kv_stats", level: 3, deps: &["kv_count", "kv_values_sum", "kv_keys_sorted"],
            prompt: "请写一个 Python 函数 `pipeline_kv_stats(db)`，调用 kv_count、kv_values_sum、kv_keys_sorted 返回键为 count、sum、keys 的字典。",
            signature: "def pipeline_kv_stats(db):",
            test_asserts: "st = pipeline_kv_stats({'b': 10, 'a': 20})\nassert st['count'] == 2 and st['sum'] == 30 and st['keys'] == ['a', 'b']",
        },
        MegaFuncSpec {
            id: "M12_12", subsystem: "M12_TaskPipeline", fn_name: "pipeline_task_summary", level: 3, deps: &["count_pending_tasks", "compute_makespan"],
            prompt: "请写一个 Python 函数 `pipeline_task_summary(tasks)`，调用 count_pending_tasks 与 compute_makespan 返回键为 pending 与 makespan 的字典。",
            signature: "def pipeline_task_summary(tasks):",
            test_asserts: "ts = [{'duration': 4, 'done': False}, {'duration': 9, 'done': True}, {'duration': 6, 'done': False}]\nassert pipeline_task_summary(ts) == {'pending': 2, 'makespan': 10}",
        },
    ]
}
