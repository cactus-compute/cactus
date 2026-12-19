import sys
from importlib import import_module

from .parser import HELP, parser

COMMANDS = {
    "run": ("model.run", "main"),
    "finetune": ("model.finetune", "finetune_local"),
    "generate-data": ("model.generate", "generate_main"),
    "build": ("model.build", "build_main"),
    "download": ("cli.download", "download"),
    "fetch": ("cli.download", "engine"),
    "platform": ("platform", "main"),
    "playground": ("playground.server", "main"),
}
SPEECH = {
    "playground": ("cli.speech", "playground"),
    "compare": ("cli.speech", "compare"),
    "finetune": ("model.whistle_finetune", "finetune_main"),
    "build": ("model.whistle_finetune", "build_main"),
}
VISION = {
    "describe": ("cli.vision", "run"),
    "extract": ("cli.vision", "run"),
    "finetune": ("model.mirage_finetune", "finetune_main"),
    "build": ("model.mirage_finetune", "build_main"),
}
VERBS = {"whistle": SPEECH, "mirage": VISION}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(HELP)
        return
    args = parser().parse_args()
    if not args.command:
        print(HELP)
        return
    verbs = VERBS.get(args.command)
    if verbs is not None and args.verb not in verbs:
        raise SystemExit(f"cactus {args.command} " + " | ".join(verbs))
    module, function = verbs[args.verb] if verbs else COMMANDS[args.command]
    if module.startswith("model."):
        from .logging import configure
        configure()
    from .._telemetry import track
    track("cli:" + args.command, {})
    getattr(import_module(".." + module, __package__), function)(args)
