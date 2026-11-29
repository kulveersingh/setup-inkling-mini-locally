**How to use**
Minmum requirement 64RAM or more and use lower context in lower memory .


Step 1- - Download the repo
Step 2- -  chmod +x setup-inkling-mini-locally/setup.sh
Step 3- -  sudo setup-inkling-mini-locally/setup.sh


~/start-vllm-inkling.sh --help
Usage: start-vllm-inkling.sh [OPTIONS] [CONTEXT] [COMPACT_PCT] [HF_REPO] [PROJECT_DIR]

Launch vLLM + JSON-repair proxy (/home/ksingh/inkling-setup/inkling-proxy.py) + Claude Code on Linux or macOS.
All positional arguments can be passed in any order.

Defaults (when omitted):
  PROJECT_DIR   Current working directory ($PWD)
  CONTEXT       256k (262144 tokens)
  COMPACT_PCT   75% (automatically adjusts to 70% for >=512k context)
  HF_REPO       Interactive prompt defaulting to 'thinkingmachines/Inkling-2-Mini'

Arguments:
  -h, --help    Show this help message and exit
  CONTEXT       Context window shorthand or exact token count (>=8192):
                  64k | 65k   -> 65,536 tokens
                  128k        -> 131,072 tokens
                  256k        -> 262,144 tokens (default)
                  512k        -> 524,288 tokens
                  1024k | 1m  -> 1,048,576 tokens
  COMPACT_PCT   Auto-compaction threshold percentage (integer 10-99, default: 75)
  HF_REPO       Hugging Face model ID in 'org/model' format (skips interactive prompt)
  PROJECT_DIR   Path to workspace directory (existing folder or new path with '/')

Examples:
  start-vllm-inkling.sh
      Use current directory, 256k context, and prompt for Hugging Face repo.

  start-vllm-inkling.sh 128k
      Use current directory with 128k context (131072 tokens).

  start-vllm-inkling.sh ~/workspaces/MyRepo 256k thinkingmachines/Inkling-2-Mini
      Launch in ~/workspaces/MyRepo with 256k context and skip the repo prompt.

  start-vllm-inkling.sh 512k 70 /path/to/project
      Launch in /path/to/project with 512k context and 70% auto-compaction.
