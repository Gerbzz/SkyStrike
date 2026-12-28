#[path = "../../build_support/windows_icon.rs"]
mod windows_icon;

fn main() {
    windows_icon::embed_version_only(
        "skystrike-cli",
        "SkyStrike CLI Diagnostics Utility",
        "skystrike-cli.exe",
    );
}
