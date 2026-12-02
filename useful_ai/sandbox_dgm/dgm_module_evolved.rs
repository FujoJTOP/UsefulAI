// Useful AI Isolated Darwin Gödel Machine (DGM) Sandbox Module
pub fn lr_warmup(step: i32, peak: f32) -> f32 {
    peak / (step as f32) // BUG
}

pub fn lerp_w(a: f32, b: f32, alpha: f32) -> f32 {
    (1.0 - alpha) * a + alpha * b
}

pub fn strip_user_tail(s: &str) -> &str {
    s // BUG
}

pub fn iq_per_gb(score: f32, vram_gb: f32) -> f32 {
    score / vram_gb // BUG
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn test_lr_warmup() { assert_eq!(lr_warmup(0, 1.0), 0.0); assert_eq!(lr_warmup(5, 1.0), 0.5); assert_eq!(lr_warmup(12, 1.0), 1.0); }
    #[test] fn test_lerp_w() { assert!((lerp_w(2.0, 6.0, 0.25) - 3.0).abs() < 1e-5); assert!((lerp_w(1.0, 5.0, 0.5) - 3.0).abs() < 1e-5); }
    #[test] fn test_strip_user_tail() { assert_eq!(strip_user_tail("你好\n用户：再见"), "你好"); assert_eq!(strip_user_tail("正常回复"), "正常回复"); }
    #[test] fn test_iq_per_gb() { assert!((iq_per_gb(80.0, 2.0) - 40.0).abs() < 1e-5); assert!((iq_per_gb(10.0, 0.0) - 100.0).abs() < 1e-4); }
}
