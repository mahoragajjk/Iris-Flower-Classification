# 🐈‍⬛ Iris Flower Classification — The Cats Have Taken Over

<div align="center">

### Three flowers walked into a classifier. One cat walked out with a model card.

![A curious cat inspecting the Iris project](assets/cats/curious-cat.jpg)

*“I was promised tuna. Why am I comparing petal widths?”*

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white) ![Scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

**Built with Python, powered by Logistic Regression, emotionally supported by cats.** 🐈‍⬛

</div>

---

## 🐾 The mission

Teach a beginner-friendly classifier to identify an Iris flower as **Setosa**, **Versicolor**, or **Virginica** from four measurements. The project walks through loading data, exploring and plotting it, splitting it into train and test sets, fitting Logistic Regression, making predictions, and checking accuracy.

No sentient flowers. No claims of world domination. Just a small, classic supervised-learning exercise and a suspicious number of cats.

## 🧭 Project map

```mermaid
flowchart LR
    A[Load Iris data] --> B[Explore rows and labels]
    B --> C[Visualize measurements]
    C --> D[Train-test split]
    D --> E[Fit Logistic Regression]
    E --> F[Predict held-out flowers]
    F --> G[Score accuracy]
    G --> H[Cat takes credit]
```

## 🌼 The dataset: four features, three flower classes

The notebook loads Scikit-learn's built-in Iris dataset with `datasets.load_iris()`, then uses Pandas to create a table with the four measurements and numeric target labels. It contains **150 observations**, four numeric measurements in centimeters, and three species labels.

| Feature | What it measures | Cat translation |
|---|---|---|
| Sepal length | Length of the outer flower part | “Long or smol?” |
| Sepal width | Width of the outer flower part | “Wide stance detected.” |
| Petal length | Length of the inner flower part | “This one has range.” |
| Petal width | Width of the inner flower part | “Tiny ruler, huge responsibility.” |

| Target label | Species |
|---|---|
| `0` | Setosa |
| `1` | Versicolor |
| `2` | Virginica |

![A curious cat](assets/cats/curious-cat.jpg)

*150 samples. 4 features. Infinite possibilities. Zero social life.*

### Feature sketch

```text
One flower → [sepal length, sepal width, petal length, petal width] → species
                  numeric measurements                         label
```

## 🔎 EDA: let the data introduce itself

Exploratory data analysis (EDA) means checking what is present before asking a model to learn from it. Inspect the first rows, column names, data types, missing values, class counts, and summary statistics. A pair plot or scatter plot can show how measurements vary by species; the plots help you understand separation but do not prove how a model will perform on new data.

```python
from sklearn import datasets
import pandas as pd

iris = datasets.load_iris()
df = pd.DataFrame(iris["data"], columns=iris["feature_names"])
df["target"] = iris["target"]
df["target_names"] = df["target"].map(dict(enumerate(iris["target_names"])))

display(df.head())
display(df.describe())
print(df["target_names"].value_counts())
```

![Judgmental cat checks the data](assets/cats/judgmental-cat.jpg)

*“I found three labels and one human who forgot to check for missing values.”*

## 📊 Visualization: make the measurements visible

The pair plot below is created by the example above. Each scatter plot compares two measurements, and color indicates the species. Setosa often separates clearly in petal measurements in this dataset; inspect the generated chart rather than assuming every pair of features separates every class perfectly.

![Cat keyboard](assets/cats/keyboard-cat.jpg)

*Finally, data I can see. The cat has requested larger axis labels.*

## ✂️ Train-test split: practice set and surprise quiz

The notebook first holds out 25% of the rows, then makes a second 25% validation split from the remaining training pool. It does not set `random_state`, so the exact scores can change when the cells are rerun. Here is a reproducible alternative split; it illustrates the same idea but uses a 20% holdout and is not the notebook's exact split.

```python
from sklearn.model_selection import train_test_split

X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = df["species_id"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

![Two cats negotiate test separation](assets/cats/surprised-cat-1.jpg)

*You train. I test. We do not exchange answer keys.*

## 🧠 Logistic Regression: the decision-making cat

Despite its name, Logistic Regression is commonly used for **classification**. It learns class probabilities from the input features, then predicts a class. For three Iris species, Scikit-learn handles the multiclass setup. This example uses the default solver with a higher iteration limit to give optimization room to converge.

![CatLolCatExample](assets/cats/lolcat.jpg)

*“Bro thinks he's the next OpenAI. The model is three species and a dream.”*

### `model.fit(X_train, y_train)` — study time

`fit` estimates model parameters from the training features and their known labels. In cat terms: the cat is studying examples instead of knocking the plant over.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
```

![Cat keyboard pretending to train](assets/cats/keyboard-cat.jpg)

*The cat has entered the training phase. Let him cook.*

### `model.predict(X_test)` — name that flower

`predict` applies the fitted model to new feature rows and returns a predicted class for each one. It cannot work until the model has been fitted.

```python
predictions = model.predict(X_test)
predicted_species = iris.target_names[predictions]
print(predicted_species[:5])
```

![Cat stares into the camera with resolve](assets/cats/staring-cat-2.jpg)

*“I have made my decision. This flower is… probably not a snack.”*

### `model.score(X_test, y_test)` — the report card

For a classifier, `.score()` returns **mean accuracy** on the supplied data: the fraction of predictions that match the true labels. Here, the test set is used so the score estimates performance on held-out rows. The actual result depends on the split and model; run the notebook to obtain it.

```python
accuracy = model.score(X_test, y_test)
print(f"Test accuracy: {accuracy:.2%}")
```

![Surprised cat sees the score](assets/cats/surprised-cat-night.jpg)

*Please do not be 0.42. Please do not be 0.42. Please do not—*<br>
*Certified sklearn moment. Accuracy is not the whole story, but it is a start.*

## 🧪 Reproduce the example

The snippet assumes the Python packages listed below and uses Scikit-learn's built-in Iris data. If your notebook uses a downloaded CSV or different variable names, follow that notebook's setup instead.

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Open the project's `.ipynb` notebook and run its cells from top to bottom. If using the compact example in this README, create a Python file or notebook cell with the code snippets in order. No fixed accuracy is stated here because the repository's executed output was not supplied.

![Cat threatens the keyboard](assets/cats/keyboard-blocker-cat.jpg)

*One typo. My entire career is over. The cat has pressed Shift.*

## 🏆 Results, with no imaginary numbers

The table reports the validation and cross validation outputs saved in the notebook. Re-run the notebook to recalculate them; its random splits can produce different values. Add a plot or confusion matrix only if it comes from an actual notebook run.

| Evaluation | Result |
|---|---|
| Logistic Regression validation accuracy | **92.86%** in the notebook's saved output (`model.score(Xv, yv)`) |
| Five fold cross validation mean | **95.49%** in the saved output, evaluated on the outer training pool |
| Manual petal length baseline | **94.64%** in the saved output |
| Split behavior | Random 25% outer holdout, then random 25% validation split; no fixed seed |

These are the notebook's recorded outputs, not guaranteed results for a fresh run because its splits are unseeded. The notebook's closing markdown says “97 percent accuracy,” but the saved Logistic Regression validation output is 92.86%; this README reports the measured outputs instead of that unsupported closing claim. The call `model.score(x_train, y_train)` in the notebook evaluates on data that includes rows used to fit the model, so it should not be presented as a held-out test score.

---

## THE OFFICIAL CAT DEPARTMENT OF MACHINE LEARNING

The cats reviewed the workflow and unanimously approved more snacks.

### 1. The Confused Cat Department

| Exhibit | Museum label |
|---|---|
| ![Curious cat](assets/cats/curious-cat.jpg) | **The Feature Inspector** — “Four columns? I only have two eyes.” |
| ![Surprised cat](assets/cats/surprised-cat.jpg) | **The Label Revelation** — “The target column was the flowers we met along the way.” |

### 2. The Debugging Department

| Exhibit | Museum label |
|---|---|
| ![Keyboard kitten](assets/cats/keyboard-cat.jpg) | **The Keyboard Incident** — The cat typed `pritn()` and blamed the kernel. |
| ![Angry kitten](assets/cats/angry-kitten.jpg) | **Traceback at 2 AM** — One typo; twelve tabs; zero chill. |

### 3. The Overfitting Department

| Exhibit | Museum label |
|---|---|
| ![Judgmental cat](assets/cats/judgmental-cat.jpg) | **The Training Score Bragger** — 100% on training data? The test set has questions. |
| ![Cat staring](assets/cats/staring-cat.jpg) | **The Generalization Auditor** — “Show me the held-out data.” |

### 4. The Jupyter Notebook Trauma Department

| Exhibit | Museum label |
|---|---|
| ![Cat on laptop](assets/cats/cat-on-laptop.jpg) | **Kernel Restart #17** — It was working before the restart. This is a scientific mystery. |
| ![Cat using computer](assets/cats/cat-using-computer.jpg) | **Cell `[ * ]` Forever** — The dataset is datasetting. The kernel is thinking about it. |

### 5. The Model Training Department

| Exhibit | Museum label |
|---|---|
| ![Computer cat](assets/cats/computer-cat.jpg) | **The Fit Ceremony** — `model.fit(X_train, y_train)`; textbooks before naps. |
| ![Cat blocking work](assets/cats/keyboard-blocker-cat.jpg) | **Let Him Cook** — The cat has seen the training rows. Confidence is rising. |

### 6. The Accuracy Anxiety Department

| Exhibit | Museum label |
|---|---|
| ![Surprised night cat](assets/cats/surprised-cat-night.jpg) | **The Score Refresh** — `model.score(...)` loading… paws sweating. |
| ![Orange cat meme](assets/cats/cat-meme.jpg) | **Ego Inflation Pending** — “Bro trained for 3 seconds and called himself an AI engineer.” |

### 7. The Final Boss: `NotFittedError`

| Exhibit | Museum label |
|---|---|
| ![Angry cat](assets/cats/angry-kitten.jpg) | **One does not simply escape a `NotFittedError`** — call `.fit()` before `.predict()`. |
| ![Cat staring at camera](assets/cats/staring-cat-2.jpg) | **The Error Has Been Read** — Trust the process. Inspect the traceback. |

### 8. The Certified AI Engineer Department

| Exhibit | Museum label |
|---|---|
| ![Lolcat](assets/cats/lolcat.jpg) | **The Graduation Portrait** — “Nah, I’d classify.” |
| ![Sleeping cat](assets/cats/sleeping-cat.jpg) | **The Algorithm Has No Enemies** — Except the alarm clock and a missing import. |

---

## 😿 Machine Learning emotional damage timeline

| Stage | Emotional condition | Cat's status report |
|---|---|---|
| Data loading | Confidence | ![Curious cat](assets/cats/curious-cat.jpg) *“Easy. I can read CSV.”* |
| EDA | Curiosity | ![Judgmental cat](assets/cats/judgmental-cat.jpg) *“Why is this column called target?”* |
| Visualization | Confusion | ![Surprised cat](assets/cats/surprised-cat.jpg) *“The dots are doing what now?”* |
| Train-test split | Suspicion | ![Staring cat](assets/cats/staring-cat.jpg) *“You kept some rows secret?”* |
| Model training | Hope | ![Computer cat](assets/cats/computer-cat.jpg) *“The cat has entered the training phase.”* |
| `NotFittedError` | Despair | ![Angry kitten](assets/cats/angry-kitten.jpg) *“I predicted before fitting. Skill issue.”* |
| Successful prediction | Euphoria | ![Curious cat](assets/cats/cat-on-laptop.jpg) *“It named a flower!”* |
| Final accuracy | Ego inflation | ![Lolcat](assets/cats/lolcat.jpg) *“Move aside, botanists.”* |

---

## 🗣️ Cat ↔ developer stand-up

<details>
<summary>Eight brief conversations from the lab (click to expand)</summary>

**1 — The score**<br>
Developer: “The model got 98%.”<br>
Cat: “On the test set?”<br>
Developer: “…”<br>
Cat: “I will wait.”

**2 — The fit**<br>
Developer: “Why did predict fail?”<br>
Cat: “Did you fit the model?”<br>
Developer: “I thought it would intuit the vibes.”

**3 — The split**<br>
Developer: “I used the same rows for training and testing.”<br>
Cat: “So the quiz had the answer key?”<br>
Developer: “Technically—”<br>
Cat: “No.”

**4 — The features**<br>
Developer: “The model uses four measurements.”<br>
Cat: “Does it use tuna?”<br>
Developer: “No.”<br>
Cat: “Then it is not a complete model.”

**5 — The notebook**<br>
Developer: “The cell is still running.”<br>
Cat: “Have you tried restarting the kernel?”<br>
Developer: “That is what caused this.”

**6 — The warning**<br>
Developer: “Convergence warning.”<br>
Cat: “Increase `max_iter`, then check the result.”<br>
Developer: “You know sklearn?”<br>
Cat: “I know warnings.”

**7 — The labels**<br>
Developer: “I mapped `0` to Setosa.”<br>
Cat: “And `1`?”<br>
Developer: “Versicolor.”<br>
Cat: “The dataset is datasetting.”

**8 — The promotion**<br>
Developer: “I trained for three seconds. Am I an AI engineer?”<br>
Cat: “You have a working baseline.”<br>
Developer: “That sounds less dramatic.”<br>
Cat: “It is more accurate.”

</details>

## 🧰 Tools in the cat's toolbox

| Tool | Job in this project |
|---|---|
| Python | Runs the notebook and model code |
| NumPy | Numerical computing foundation |
| Pandas | Tabular data inspection and handling |
| Matplotlib | Plotting foundation |
| Seaborn | Statistical visualizations, such as pair plots |
| Scikit-learn | Iris dataset, train-test split, Logistic Regression, evaluation |
| Jupyter Notebook | Interactive, cell-by-cell workflow |

![Cat resting on laptop](assets/cats/sleepy-laptop-cat.jpg)

*The tools are installed. The cat is emotionally unavailable until snack time.*

## 🗂️ Suggested repository layout

```text
iris-flower-classification/
├── README.md
├── the classic Iris Data set-checkpoint.ipynb
├── assets/
│   └── cats/                 # Optional: save licensed cat images here
├── requirements.txt          # Optional: pin your actual package versions
└── .gitignore
```

## 🖼️ Image sources and attribution

This README embeds 17 distinct photographs/meme images from the local `assets/cats/` folder. Captions are original project commentary; the source images are not edited. The table lists each credited author and license. Keep the linked file pages (or equivalent attribution) if you move any image into `assets/cats/`.

| Image | Creator | License / source page |
|---|---|---|
| [A pet cat curiously looking at the camera man](https://commons.wikimedia.org/wiki/File:A_pet_cat_curiously_looking_at_the_camera_man.jpg) | Kaushlendrapathe | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| [Surprised cat](https://commons.wikimedia.org/wiki/File:Surprised_cat.jpg) | TOBERTZ CHAVEZ | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Surprised cat at night](https://commons.wikimedia.org/wiki/File:Surprised_cat_at_night.jpg) | Feitidede | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Computer Using Cat](https://commons.wikimedia.org/wiki/File:Computer_Using_Cat.jpg) | EvanLovely (Flickr) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Cat staring at camera](https://commons.wikimedia.org/wiki/File:Cat_staring_at_camera.jpg) | Dennisbowers07 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Judgemental Cat](https://commons.wikimedia.org/wiki/File:Judgemental_Cat.jpg) | TimeWager | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Cat keyboard](https://commons.wikimedia.org/wiki/File:Cat_keyboard.jpg) | slava | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Surprised Cat 1](https://commons.wikimedia.org/wiki/File:Surprised_Cat_1.JPG) | Matthew Paul Argall | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| [CatLolCatExample](https://commons.wikimedia.org/wiki/File:CatLolCatExample.jpg) | Paulo Ordoveza | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Cat using computer](https://commons.wikimedia.org/wiki/File:Cat_using_computer.jpg) | Jeanne boleyn | Public domain (author dedication) |
| [Cat on a laptop](https://commons.wikimedia.org/wiki/File:Cat_on_a_laptop.jpg) | Liew0100 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| [Cat resting on a laptop](https://commons.wikimedia.org/wiki/File:Cat_resting_on_a_laptop.jpg) | Emnamizouni | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Angry kitten](https://commons.wikimedia.org/wiki/File:Angry_kitten.jpg) | Alyoschinael | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [You shall not work](https://commons.wikimedia.org/wiki/File:You_shall_not_work.jpg) | Platdujour | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [A sleeping cat](https://commons.wikimedia.org/wiki/File:A_sleeping_cat.jpg) | WFan | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Cat Meme](https://commons.wikimedia.org/wiki/File:Cat_Meme.jpg) | Jennifer Williams | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |
| [Cat staring towards camera](https://commons.wikimedia.org/wiki/File:Cat_staring_towards_camera.jpg) | Brandon Oh | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |

All 17 images are already included under `assets/cats/` and embedded locally. Keep the attribution and license details above with the files.

## 🚀 Put it on GitHub

1. Save this file as `README.md` in your project root.
2. Open each source image page in the attribution table and confirm the current license before making local copies or adapting an image.
3. Replace any example notebook filename, package instructions, or model settings with the ones your project actually uses.
4. Run your notebook and replace the “Run the notebook to calculate” result with the observed test score. Add screenshots only if they are real project outputs.
5. Commit `README.md` (and optional `assets/cats/`) and push to GitHub.

<div align="center">

### The algorithm has no enemies. The cat has several.

**Built with Python, powered by Logistic Regression, emotionally supported by cats.** 🐈‍⬛

</div>

