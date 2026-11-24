import argparse
import logging
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--threat-replay",
        metavar="VIDEO",
        help="inspect threat decisions on a recording without game input",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="log every frame and exit (requires --threat-replay)",
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=10,
        help="axis-aligned threat safety margin in pixels (default: 10)",
    )
    args = parser.parse_args()

    if args.headless and not args.threat_replay:
        parser.error("--headless requires --threat-replay")
    if args.margin < 0:
        parser.error("--margin must be non-negative")

    if args.threat_replay:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.threat_replay and args.headless:
        from ui.threat_replay_window import run_headless_replay

        run_headless_replay(args.threat_replay, margin=args.margin)
        return 0

    from PySide6.QtWidgets import QApplication

    app = QApplication([sys.argv[0]])
    if args.threat_replay:
        from ui.threat_replay_window import ThreatReplayWindow

        window = ThreatReplayWindow(
            args.threat_replay,
            margin=args.margin,
        )
    else:
        from ui.main_window import MainWindow

        window = MainWindow()

    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
