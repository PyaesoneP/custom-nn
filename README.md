# Is there a cat in it?

A convolutional neural network written by hand in NumPy: forward pass, backpropagation, Adam and all, with no deep learning library. It looks at a photo and says whether there is a cat in it, and runs as a small web app with a monitoring page.

**[Try it](https://cat-classifier-899084497532.asia-southeast1.run.app)** · **[See how it is doing](https://cat-classifier-899084497532.asia-southeast1.run.app/dashboard)**

![The classifier: a cat photo on the left, and on the right the 64 by 64 pixel version the network sees with the answer "Yes, a cat"](docs/images/classifier.webp)

## The network

```
Input 64×64×3
  Conv 16 → ReLU → Conv 16 → ReLU → MaxPool    32×32×16
  Conv 32 → ReLU → Conv 32 → ReLU → MaxPool    16×16×32
  Flatten                                      8192
  Dense 128 → ReLU → Dense 64 → ReLU → Dense 1 → Sigmoid
```

It has 1,073,682 parameters, nearly all of them in the first dense layer. Training used Adam for 120 epochs, batches of 32, light weight decay (5×10⁻⁵) and augmented copies of the training images.

- [How it works](docs/how-it-works.md): every operation and its gradient, with shapes.
- [Fighting overfitting on 209 images](docs/overfitting.md): four attempts, including one that made things much worse.

## Results

| Model | Train | Test | What changed |
| --- | --- | --- | --- |
| Always answer "cat" | 34% | 66% | The score to beat |
| Dense network | 98% | 80% | Four dense layers, no convolutions |
| CNN v1 | 100% | 84% | Four conv and three dense layers, 2.1M parameters |
| CNN v2 | 100% | 66% | Heavy dropout and a much smaller network |
| CNN v3 | 100% | 86% | Conv filters restored, light weight decay, random flips |
| CNN v4 | 100% | 84% | Four augmented versions of each training image |

**Read these with care.** The test set is 50 images, so one photo moves the score by two points and the margin of error is about ten. The difference between 84% and 86% means nothing. The network has also memorised its 209 training images, so expect mistakes on photos unlike them.

## Run it

You need Python 3.11 or later.

```bash
git clone https://github.com/PyaesoneP/custom-nn.git
cd custom-nn
pip install -r requirements.txt
python main.py                  # http://localhost:8080
```

With Docker:

```bash
docker build -t cat-classifier .
docker run -p 8080:8080 cat-classifier
```

Run the tests, which include numerical checks of the gradients:

```bash
pip install -r requirements-dev.txt
pytest
```

To retrain, open `custom-nn.ipynb`. The weights live in `model/parameters.npz`.

## API

| Method | Path | |
| --- | --- | --- |
| `POST` | `/predict` | Classify one image, up to 5 MB |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive API reference |
| `GET` | `/api/monitor/report` | Everything the dashboard shows |
| `GET` | `/api/monitor/{summary,performance,confidence,drift,recent}` | One part of it |

Each address can send 30 predictions a minute. Larger files get `413`; too many requests get `429`.

Monitoring is public by default. Set `MONITORING_TOKEN` to require an `X-Monitoring-Token` header, which the dashboard page then needs a proxy to add. Uploaded file names are never recorded.

## What is where

| | |
| --- | --- |
| `utils.py` | The network: layers, gradients, optimiser |
| `inference.py`, `save_model.py` | Loading the weights and predicting |
| `main.py`, `monitoring.py` | The FastAPI app, prediction log and drift checks |
| `index.html`, `dashboard.html` | The two pages |
| `tests/` | Gradient checks and API tests |

## Credits

The network follows the assignments of the [Deep Learning Specialization](https://www.deeplearning.ai/courses/deep-learning-specialization/) by DeepLearning.AI, which is also where the images come from. MIT licence, see [LICENSE](LICENSE).
