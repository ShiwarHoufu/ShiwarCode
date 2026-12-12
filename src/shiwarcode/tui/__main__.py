import argparse

from shiwarcode.core.config import get_config
from shiwarcode.tui.app import ShiwarTuiApp


# shiwar-tui 入口：解析 --replay 参数后启动 TUI
def main() -> None:
    parser = argparse.ArgumentParser(prog="shiwar-tui", description="ShiwarCode TUI")
    parser.add_argument(
        "--replay",
        metavar="RUN_ID",
        help="Replay events from a past run on connect",
    )
    args = parser.parse_args()

    config = get_config()
    app = ShiwarTuiApp(
        config.host,
        config.port,
        replay_run_id=args.replay,
        display=config.tui_display(),
    )
    app.run()


if __name__ == "__main__":
    main()
