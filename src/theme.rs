use ratatui::style::Color;

// Minimalist dark true-color palette inspired by modern calm terminal UIs.
pub const BG_CANVAS: Color = Color::Rgb(12, 12, 14);
pub const BG_SURFACE: Color = Color::Rgb(24, 24, 28);
pub const BG_STATUS: Color = Color::Rgb(16, 16, 20);
pub const BG_SELECTION: Color = Color::Rgb(52, 84, 140);

pub const FG_PRIMARY: Color = Color::Rgb(226, 226, 232);
pub const FG_BRIGHT: Color = Color::Rgb(245, 245, 250);
pub const FG_MUTED: Color = Color::Rgb(142, 144, 156);
pub const FG_DIM: Color = Color::Rgb(84, 86, 98);

pub const ACCENT_HEADING: Color = Color::Rgb(167, 139, 250); // Crisp violet
pub const ACCENT_CODE: Color = Color::Rgb(110, 215, 130); // Mint green inline code
pub const ACCENT_BOLD: Color = Color::Rgb(240, 180, 90); // Warm amber bold
pub const ACCENT_ITALIC: Color = Color::Rgb(215, 210, 175); // Soft warm italic
pub const ACCENT_LIST: Color = Color::Rgb(210, 155, 85); // Warm list markers
pub const ACCENT_BLUE: Color = Color::Rgb(110, 168, 254); // Primary agent/prompt accent
pub const ACCENT_LINK: Color = Color::Rgb(120, 180, 255); // Link blue
pub const ACCENT_GREEN: Color = Color::Rgb(110, 215, 130); // OK / offline
pub const ACCENT_YELLOW: Color = Color::Rgb(240, 180, 90); // Busy / warning / net
pub const ACCENT_RED: Color = Color::Rgb(240, 108, 118); // Error / failure

pub const DIFF_ADD_FG: Color = Color::Rgb(126, 224, 146);
pub const DIFF_ADD_BG: Color = Color::Rgb(20, 42, 28);
pub const DIFF_DEL_FG: Color = Color::Rgb(245, 132, 140);
pub const DIFF_DEL_BG: Color = Color::Rgb(46, 22, 26);
pub const DIFF_HUNK_FG: Color = Color::Rgb(130, 165, 230);
