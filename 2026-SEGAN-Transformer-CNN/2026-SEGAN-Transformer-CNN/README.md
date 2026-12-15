# Transformer–CNN for FDIA localization

Huan Pan, Hang Yang, Chunning Na, and Jiayi Jin. [A transformer and CNN-based hybrid model for localization detection of false data injection attacks in smart grids](https://doi.org/10.1016/j.segan.2026.102150). *Sustainable Energy, Grids and Networks*, 45 (2026), 102150.

This release provides training and evaluation scripts configured for the IEEE 14-bus case. It excludes datasets and pretrained weights. The scripts require an external input file and have not been tested end to end in this distribution.

## Running the scripts

1. Set up a Python environment with TensorFlow, NumPy, pandas and scikit-learn. See the recorded package versions below.
2. From this directory, place the matching CSV at `data/14/att8.0.2_0.001.csv`. Preserve the original column order.
3. Run `python train.py` to write a checkpoint with prefix `model_data/14/catransCNN`. Back up any existing checkpoint first.
4. Run `python evaluate.py` from the same directory to load the checkpoint and evaluate the model.

If you use these scripts in your research, please cite the article above.

## Recorded environment

The original inventory lists both tensorflow 2.5.0 and tensorflow-intel 2.12.0. Check the active runtime using `python -c "import tensorflow as tf; print(tf.__version__)"`. This inventory documents the source environment and is not a tested installation file.

```text
Py38tf25
Package                      Version
---------------------------- -------------------
absl-py                      0.15.0
apache-beam                  2.46.0
asttokens                    2.0.5
astunparse                   1.6.3
attrs                        21.4.0
backcall                     0.2.0
cachetools                   5.3.0
certifi                      2023.7.22
charset-normalizer           3.1.0
cloudpickle                  2.2.1
colorama                     0.4.6
comm                         0.1.2
contextlib2                  21.6.0
contourpy                    1.0.7
crcmod                       1.7
cycler                       0.11.0
debugpy                      1.6.7
decorator                    5.1.1
dill                         0.3.1.1
docopt                       0.6.2
executing                    0.8.3
fastavro                     1.7.4
fasteners                    0.18
flatbuffers                  1.12
fonttools                    4.39.2
gast                         0.4.0
google-auth                  2.16.2
google-auth-oauthlib         0.4.6
google-pasta                 0.2.0
google-vizier                0.1.6
googleapis-common-protos     1.59.1
greenlet                     2.0.2
grpcio                       1.34.1
grpcio-tools                 1.48.2
h5py                         3.1.0
hdfs                         2.7.0
httplib2                     0.21.0
idna                         3.4
importlib-metadata           6.1.0
importlib-resources          5.12.0
ipykernel                    6.25.0
ipython                      8.12.0
jax                          0.4.13
jedi                         0.18.1
joblib                       1.2.0
jupyter_client               8.1.0
jupyter_core                 5.3.0
keras                        2.12.0
keras-nightly                2.5.0.dev2021032900
Keras-Preprocessing          1.1.2
kiwisolver                   1.4.4
libclang                     16.0.0
lxml                         4.9.2
Markdown                     3.4.1
MarkupSafe                   2.1.2
matplotlib                   3.5.3
matplotlib-inline            0.1.6
ml-collections               0.1.1
ml-dtypes                    0.2.0
nest-asyncio                 1.5.6
networkx                     3.1
numpy                        1.19.5
oauthlib                     3.2.2
objsize                      0.6.1
opt-einsum                   3.3.0
orjson                       3.9.1
packaging                    23.0
pandas                       1.1.5
parso                        0.8.3
pickleshare                  0.7.5
Pillow                       9.4.0
pip                          23.0.1
platformdirs                 2.5.2
portpicker                   1.5.2
prompt-toolkit               3.0.36
proto-plus                   1.22.3
protobuf                     3.20.3
psutil                       5.9.5
pure-eval                    0.2.2
pyarrow                      9.0.0
pyasn1                       0.4.8
pyasn1-modules               0.2.8
pydot                        1.4.2
Pygments                     2.15.1
pymongo                      3.13.0
pynput                       1.7.6
pyparsing                    3.0.9
python-dateutil              2.8.2
pytz                         2022.7.1
pywin32                      305.1
PyYAML                       6.0
pyzmq                        25.1.0
regex                        2023.6.3
requests                     2.28.2
requests-oauthlib            1.3.1
rsa                          4.9
scikit-learn                 1.2.2
scipy                        1.10.1
seaborn                      0.12.2
setuptools                   65.6.3
six                          1.16.0
spektral                     1.3.0
SQLAlchemy                   1.4.0
stack-data                   0.2.0
tensorboard                  2.11.2
tensorboard-data-server      0.6.1
tensorboard-plugin-wit       1.8.1
tensorflow                   2.5.0
tensorflow-estimator         2.5.0
tensorflow-gnn               0.5.1
tensorflow-intel             2.12.0
tensorflow-io-gcs-filesystem 0.31.0
termcolor                    1.1.0
threadpoolctl                3.1.0
tornado                      6.3.2
tqdm                         4.65.0
traitlets                    5.7.1
typing_extensions            4.7.1
urllib3                      1.26.15
wcwidth                      0.2.5
Werkzeug                     2.2.3
wheel                        0.38.4
wincertstore                 0.2
wrapt                        1.12.1
xlrd                         1.2.0
zipp                         3.15.0
zstandard                    0.21.0
```
