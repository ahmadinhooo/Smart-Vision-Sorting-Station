from pathlib import Path
import cv2
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from vision import features, COLORS

X, y = [], []
for color in COLORS:
    count = 0
    for path in sorted((Path('dataset') / color).glob('*.jpg')):
        image = cv2.imread(str(path))
        if image is not None:
            X.append(features(image))
            y.append(color)
            count += 1
    if count < 10:
        raise ValueError(f'Collect at least 10 images for {color}')
    print(color, count)
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
model = SVC(kernel='rbf', C=10, gamma='scale')
model.fit(Xtr, ytr)
pred = model.predict(Xte)
print('Test accuracy:', accuracy_score(yte, pred))
print(classification_report(yte, pred, zero_division=0))
joblib.dump(model, 'sorting_model.pkl')
