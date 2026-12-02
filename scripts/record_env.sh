#!/usr/bin/env bash
{
  echo "date: $(date)"
  echo "machine: $(sysctl -n hw.model)"
  echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
  echo "cores: $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null) performance / $(sysctl -n hw.ncpu) total"
  echo "ram_gb: $(( $(sysctl -n hw.memsize) / 1073741824 ))"
  echo "macos: $(sw_vers -productVersion)"
  echo "python: $(python3 --version 2>&1)"
  python3 -c "import numpy, pandas, numba; print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('numba', numba.__version__)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_uncommitted_files: $(git status --porcelain | wc -l | tr -d ' ')"
  echo "time_limit_s: 300"
  echo "max_stored: 5000000"
  echo "parallel_jobs: JOBS=?, WJOBS=?"
} > results/ENVIRONMENT.txt
pip freeze > results/requirements-frozen.txt
cat results/ENVIRONMENT.txt