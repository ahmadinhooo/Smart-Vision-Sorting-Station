"""Train and evaluate the shape SVM on photos from the USB camera."""
from pathlib import Path
import cv2
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from shape_vision import SHAPES, shape_features


def main():
    X, y = [], []
    for label in SHAPES:
        folder = Path("shape_dataset") / label
        valid = 0
        for path in sorted(folder.glob("*.jpg")):
            image = cv2.imread(str(path))
            feat = shape_features(image)
            if feat is not None:
                X.append(feat)
                y.append(label)
                valid += 1
        print(f"{label}: {valid} usable images")
        if valid < 10:
            raise ValueError(
                f"Need at least 10 clear photos for {label} in {folder}"
            )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10))
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print("Shape test accuracy:", accuracy_score(y_test, predictions))
    print(classification_report(y_test, predictions, zero_division=0))
    joblib.dump(model, "shape_model.pkl")
    print("Saved shape_model.pkl")


if __name__ == "__main__":
    main()
