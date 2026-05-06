#!/usr/bin/env bash
set -euo pipefail

# Patch a fresh Holodeck clone for reproducible scene generation.
#
# Applies fixes for:
#   1. Multiprocessing deadlock in object_selector.py and small_objects.py
#   2. THOR_COMMIT_ID comparison bug for custom asset versions
#   3. moviepy v2 incompatibility
#   4. Deterministic LLM calls (temperature=0, seed=42)
#   5. LLM response caching for reproducible reruns
#   6. Global random seeds
#
# Usage:
#   git clone https://github.com/allenai/Holodeck.git ~/Holodeck
#   bash patch_holodeck.sh ~/Holodeck

HOLODECK_DIR="${1:?Usage: patch_holodeck.sh <holodeck-dir>}"

if [ ! -f "$HOLODECK_DIR/ai2holodeck/main.py" ]; then
    echo "ERROR: $HOLODECK_DIR does not look like a Holodeck repo"
    exit 1
fi

echo "Patching Holodeck at $HOLODECK_DIR..."

# 1. Disable multiprocessing in object_selector.py (fixes hang at "Selecting objects")
echo "  [1/6] Disabling multiprocessing in object_selector.py..."
sed -i 's/self.multiprocessing = True/self.multiprocessing = False/' \
    "$HOLODECK_DIR/ai2holodeck/generation/object_selector.py"

# 2. Replace multiprocessing.Pool with sequential execution in small_objects.py
echo "  [2/6] Removing multiprocessing pool in small_objects.py..."
python3 -c "
path = '$HOLODECK_DIR/ai2holodeck/generation/small_objects.py'
with open(path) as f:
    content = f.read()

old = '''        pool = multiprocessing.Pool(processes=4)
        results = pool.map(self.select_small_objects_per_receptacle, packed_args)
        pool.close()
        pool.join()'''

new = '        results = [self.select_small_objects_per_receptacle(args) for args in packed_args]'

if old in content:
    content = content.replace(old, new)
    with open(path, 'w') as f:
        f.write(content)
    print('    Patched small_objects.py')
else:
    print('    small_objects.py already patched or pattern not found')
"

# 3. Fix THOR_COMMIT_ID for custom asset version strings
echo "  [3/6] Fixing THOR_COMMIT_ID comparison in constants.py..."
sed -i 's/if ASSETS_VERSION > "2023_09_23":/if ASSETS_VERSION == "2024_08_16":/' \
    "$HOLODECK_DIR/ai2holodeck/constants.py"

# 4. Add deterministic LLM settings (temperature=0, seed=42)
echo "  [4/6] Setting deterministic LLM parameters in holodeck.py..."
python3 -c "
path = '$HOLODECK_DIR/ai2holodeck/generation/holodeck.py'
with open(path) as f:
    content = f.read()

old = '''self.llm = OpenAI(
            model_name=LLM_MODEL_NAME,
            max_tokens=2048,
            openai_api_key=openai_api_key,
        )'''

new = '''self.llm = OpenAI(
            model_name=LLM_MODEL_NAME,
            max_tokens=2048,
            temperature=0,
            model_kwargs={\"seed\": 42},
            openai_api_key=openai_api_key,
        )'''

if 'temperature=0' not in content:
    content = content.replace(old, new)
    with open(path, 'w') as f:
        f.write(content)
    print('    Patched LLM parameters')
else:
    print('    LLM parameters already patched')
"

# 5. Add LLM response caching for reproducible reruns
echo "  [5/6] Adding LLM response cache in holodeck.py..."
python3 -c "
import os
path = '$HOLODECK_DIR/ai2holodeck/generation/holodeck.py'
with open(path) as f:
    content = f.read()

if 'SQLiteCache' not in content:
    content = content.replace(
        'from langchain.llms import OpenAI',
        '''from langchain.llms import OpenAI
from langchain.cache import SQLiteCache
import langchain'''
    )
    content = content.replace(
        'self.llm = OpenAI(',
        '''langchain.llm_cache = SQLiteCache(database_path=os.path.expanduser(\"~/.holodeck_llm_cache.db\"))
        self.llm = OpenAI('''
    )
    with open(path, 'w') as f:
        f.write(content)
    print('    Added LLM cache')
else:
    print('    LLM cache already present')
"

# 6. Add global random seeds to main.py
echo "  [6/6] Adding global random seeds to main.py..."
python3 -c "
path = '$HOLODECK_DIR/ai2holodeck/main.py'
with open(path) as f:
    content = f.read()

seed_block = '''import random
import numpy as np
random.seed(42)
np.random.seed(42)

'''

if 'random.seed(42)' not in content:
    content = seed_block + content
    with open(path, 'w') as f:
        f.write(content)
    print('    Added global seeds')
else:
    print('    Seeds already present')
"

# 7. Fix InitialRandomSpawn seed in small_objects.py
sed -i 's/randomSeed=random.randint(0, 1_000_000_000)/randomSeed=42/' \
    "$HOLODECK_DIR/ai2holodeck/generation/small_objects.py" 2>/dev/null || true

echo ""
echo "All patches applied. Install dependencies:"
echo "  pip install moviepy==1.0.3"
echo "  pip install --extra-index-url https://ai2thor-pypi.allenai.org ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897"
