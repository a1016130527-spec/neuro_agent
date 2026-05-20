#!/usr/bin/env python3
from semantic_scoring import build_parser, score_file

if __name__ == "__main__":
    score_file(build_parser("lateralization").parse_args(), "lateralization")
