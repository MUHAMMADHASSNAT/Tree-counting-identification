#!/bin/sh
# usage: tools/run_nb.sh notebooks/xx.ipynb  -> executes in place with the project venv, then resets kernelspec for Colab
cd "$(dirname "$0")/.."
.venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=treevenv "$1"
rc=$?
.venv/Scripts/python -c "
import nbformat,sys; p=sys.argv[1]; nb=nbformat.read(p,4)
nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3'}; nbformat.write(nb,p)" "$1"
exit $rc
