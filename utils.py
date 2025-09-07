from sklearn.metrics import accuracy_score, classification_report

def train_and_evaluate(model, X_train, X_test, y_train, y_test, target_names):
    """
    Trains the model and returns accuracy and classification report.
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    return acc, report

def get_results(models, X_train, X_test, y_train, y_test, target_names):
    """
    Trains and evaluates all models, returns a list of (name, accuracy, report).
    """
    results = []
    for name, model in models.items():
        acc, report = train_and_evaluate(model, X_train, X_test, y_train, y_test, target_names)
        results.append((name, acc, report))
    return