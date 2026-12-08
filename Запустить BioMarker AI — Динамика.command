#!/bin/bash

set -e

cd -- "$(dirname -- "$0")"

if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Не найден Python для BioMarker AI. Проверьте окружение .venv в папке проекта.' >&2
    exit 1
fi

exec .venv/bin/python main.py "$@"
