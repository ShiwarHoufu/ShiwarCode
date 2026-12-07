import argparse
import sys

from shiwarcode.cli.commands.ping import cmd_ping
from shiwarcode.cli.commands.run import cmd_run
from shiwarcode.cli.commands.version import cmd_version
from shiwarcode.core.config import get_config
from shiwarcode.core.logging_setup import setup_logging


# CLI 主入口：解析命令行参数并分发到对应子命令
def main() -> None:
    parser = argparse.ArgumentParser(prog="shiwar", description="ShiwarCode CLI")
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("ping", help="Ping the core daemon")

    run_parser = subparsers.add_parser("run", help="Run an agent task")
    run_parser.add_argument("--goal", required=True, help="Goal for the agent to accomplish")

    args = parser.parse_args()

    if args.version:
        cmd_version()
        return

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    config = get_config()
    setup_logging(config)

    if args.command == "ping":
        cmd_ping(config)
    elif args.command == "run":
        cmd_run(args.goal, config)
