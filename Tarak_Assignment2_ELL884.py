import numpy as np
import pandas as pd
from collections import defaultdict

# Prepare dataset
def prepare_dataset(data):
    print("Preparing dataset...")
    X, y, pos_tags = [], [], []
    for _, row in data.iterrows():
        words = row['Sentence'].split()
        pos = eval(row['POS'])
        tags = eval(row['Tag'])
        if len(words) != len(pos) or len(words) != len(tags):
            continue
        X.append(words)
        y.append(tags)
        pos_tags.append(pos)
    print(f"Dataset prepared with {len(X)} sentences.")
    return X, y, pos_tags

# Feature extraction
def extract_features(sentence, pos_tags):
    features = np.zeros((len(sentence), num_features))
    for i, (word, pos) in enumerate(zip(sentence, pos_tags)):
        feature_tuple = (word, pos, word[0].isupper(), word.isdigit(), word[:2], word[-2:])
        if feature_tuple in feature_map:
            features[i, feature_map[feature_tuple]] = 1
    return features

# Compute potentials
def compute_potentials(features, weights):
    potentials = np.dot(weights, features.T)
    # Normalize to prevent numerical overflow
    potentials = np.clip(potentials, -10, 10)  # Clipping values to prevent overflow

    return potentials


# Forward algorithm
def forward_algorithm(potentials):
    seq_length = potentials.shape[1]
    alpha = np.zeros((num_labels, seq_length))
    alpha[:, 0] = np.exp(potentials[:, 0])
    t = 1  # Start from second time step
    while t < seq_length:
        s = 0  # Start from the first label
        while s < num_labels:
            alpha[s, t] = np.exp(potentials[s, t]) * np.sum(alpha[:, t - 1])
            s += 1  # Move to next label
        t += 1  # Move to next time step
    return alpha


# Backward algorithm
def backward_algorithm(potentials):
    seq_length = potentials.shape[1]
    beta = np.ones((num_labels, seq_length))
    t = seq_length - 2  # Start from second last time step
    while t >= 0:
        s = 0  # Start from the first label
        while s < num_labels:
            beta[s, t] = np.sum(np.exp(potentials[:, t + 1]) * beta[:, t + 1])
            s += 1  # Move to next label
        t -= 1  # Move backward in time
    return beta


# Compute gradients
def compute_gradient(features, potentials, y_indices):
    alpha = forward_algorithm(potentials)
    beta = backward_algorithm(potentials)
    Z = np.sum(alpha[:, -1])
    marginal = (alpha * beta) / Z
    grad = np.zeros_like(weights)
    t = 0  # Initialize time step
    while t < len(y_indices):
        y = y_indices[t]
        grad[y] += features[t]
        t += 1  # Move to next time step
    grad -= np.dot(marginal, features)

    # Clip gradients to prevent exploding updates
    grad = np.clip(grad, -5, 5)
    return grad



# Viterbi decoding
def viterbi_decode(potentials):
    seq_length = potentials.shape[1]
    dp = np.zeros((num_labels, seq_length))
    backtrack = np.zeros((num_labels, seq_length), dtype=int)
    dp[:, 0] = potentials[:, 0]  # Initialize first column
    t = 1  # Start at the second column
    while t < seq_length:
        s = 0  # Start at the first state
        while s < num_labels:
            scores = dp[:, t - 1] + potentials[s, t]
            backtrack[s, t] = np.argmax(scores)
            dp[s, t] = np.max(scores)
            s += 1  # Move to the next state
        t += 1  # Move to the next time step

    best_seq = np.zeros(seq_length, dtype=int)
    best_seq[-1] = np.argmax(dp[:, -1])  # Find best last state
    t = seq_length - 2  # Start at second last time step
    while t >= 0:
        best_seq[t] = backtrack[best_seq[t + 1], t + 1]
        t -= 1  # Move backward in time

    return best_seq

# Train CRF
def train_model(weights):
    print("Training CRF...")
    learning_rate = 0.07
    epoch = 0  # Initialize epoch counter

    while epoch < 10:  # Iterate over epochs
        total_loss = 0
        i = 0  # Initialize training sample index

        while i < len(X_train):  # Iterate over training sentences
            sentence = X_train[i]
            pos_tags = pos_train[i]
            tags = y_train[i]

            features = extract_features(sentence, pos_tags)
            potentials = compute_potentials(features, weights)
            y_indices = np.array([label_map[tag] for tag in tags])

            # Compute forward probabilities for log partition function Z
            alpha = forward_algorithm(potentials)
            Z = np.log(np.sum(alpha[:, -1]))

            # Correct loss computation
            loss = np.sum(potentials[y_indices, np.arange(len(y_indices))]) - Z
            total_loss += loss

            # Compute gradient
            grad = compute_gradient(features, potentials, y_indices)

            # Apply gradient updates
            weights += learning_rate * grad

            i += 1  # Move to the next training sample

        print("Epoch {}/10 - Loss: {:.4f}".format(epoch + 1, total_loss))
        epoch += 1  # Move to the next epoch

    return weights



# Predict function
def predict(weights):
    y_pred = []
    output_pred = []
    i = 0  # Initialize index
    while i < len(X_test):  # Iterate over test sentences
        sentence = X_test[i]
        pos_tags = pos_test[i]
        
        features = extract_features(sentence, pos_tags)
        potentials = compute_potentials(features, weights)
        best_indices = viterbi_decode(potentials)

        y_pred.append([list(label_map.keys())[idx] for idx in best_indices])
        word_tag_pairs = [(sentence[j], list(label_map.keys())[best_indices[j]]) for j in range(len(sentence))]
        output_pred.append(word_tag_pairs)

        # Print the sentence with its predicted tags
        print("\n\nSentence Number :", i+1)
        print("Sentence:", " ".join(sentence))
        print("Predictions:", word_tag_pairs)

        i += 1  # Move to the next sentence

    return y_pred



# Compute evaluation metrics
def compute_metrics(y_true, y_pred):
    print("Computing evaluation metrics...")

    entity_types = sorted(label_map.keys())  # Sort entities for easier debugging
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)

    for true_tags, pred_tags in zip(y_true, y_pred):
        for true, pred in zip(true_tags, pred_tags):
            if true == pred:
                tp[true] += 1
            else:
                fp[pred] += 1
                fn[true] += 1

    #compute precision, recall, and F1-score for each entity
    entity_scores = []
    total_precision, total_recall, total_f1 = 0, 0, 0
    valid_entities = 0

    entity_frequencies = defaultdict(int)  # Track entity occurrence in training set
    for tags in y_train:  # Count occurrences in training data
        for tag in tags:
            entity_frequencies[tag] += 1

    for entity in entity_types:
        precision = tp[entity] / (tp[entity] + fp[entity]) if (tp[entity] + fp[entity]) > 0 else 0
        recall = tp[entity] / (tp[entity] + fn[entity]) if (tp[entity] + fn[entity]) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        entity_scores.append((entity, precision, recall, f1, entity_frequencies[entity]))  # Include frequency

        # Sum for overall average calculation
        if (tp[entity] + fp[entity]) > 0:  # Avoid division by zero
            total_precision += precision
            total_recall += recall
            total_f1 += f1
            valid_entities += 1

    #sort by F1-score (highest to lowest)
    entity_scores.sort(key=lambda x: x[3], reverse=True)

    print("\nEntity-wise performance (Sorted by F1-score):")
    for entity, precision, recall, f1, freq in entity_scores:
        print("{}: Precision={:.4f}, Recall={:.4f}, F1={:.4f}, Frequency in Train={}".format(entity, precision, recall, f1, freq))

    #Top 3 entities
    print("\n🔝 **Top 3 Entities (Best Performance):**")
    top_3 = entity_scores[:3]
    for entity, precision, recall, f1, freq in top_3:
        print("{}: F1={:.4f}, Seen {} times in training data.".format(entity, f1, freq))

    #Bottom 3 entities
    print("\n🔻 **Bottom 3 Entities (Worst Performance):**")
    bottom_3 = entity_scores[-3:]
    for entity, precision, recall, f1, freq in bottom_3:
        print("{}: F1={:.4f}, Seen {} times in training data.".format(entity, f1, freq))

    #Computing overall average metrics
    avg_precision = total_precision / valid_entities if valid_entities > 0 else 0
    avg_recall = total_recall / valid_entities if valid_entities > 0 else 0
    avg_f1 = total_f1 / valid_entities if valid_entities > 0 else 0

    print("\n📌 **Overall Average Performance:**")
    print("Avg Precision={:.4f}, Avg Recall={:.4f}, Avg F1-score={:.4f}".format(avg_precision, avg_recall, avg_f1))

    print("\n📌 **Analysis:**")
    print("✅ **Top 3 entities appear frequently in training data.**")
    print("❌ **Bottom 3 entities appear very few times (or not at all), so the model struggles to learn them.**")

if __name__ == "__main__":
    
    # Load dataset
    print("Loading dataset...")
    train_data = pd.read_csv('ner_train.csv', encoding='utf-8')
    test_data = pd.read_csv('ner_test.csv', encoding='utf-8')
    X_train, y_train, pos_train = prepare_dataset(train_data)
    X_test, y_test, pos_test = prepare_dataset(test_data)



    # Creating feature and label maps
    print("Generating feature and label maps...")
    feature_map = {}
    label_map = {}
    index = 0
    for sentence, pos_tags, tags in zip(X_train, pos_train, y_train):
        for word, pos, tag in zip(sentence, pos_tags, tags):
            feature_tuple = (word, pos, word[0].isupper(), word.isdigit(), word[:2], word[-2:])
            if feature_tuple not in feature_map:
                feature_map[feature_tuple] = index
                index += 1
            if tag not in label_map:
                label_map[tag] = len(label_map)

    num_features = len(feature_map)
    num_labels = len(label_map)
    print("Feature map size: {}, Label map size: {}".format(num_features, num_labels))



    # Initialize parameters
    print("Initializing parameters...")
    weights = np.random.rand(num_labels, num_features)
    print("Initialized weights:", weights.shape)


    weights = train_model(weights)
    y_pred = predict(weights)
    compute_metrics(y_test, y_pred)

    #Saving Prediction in different .csv file
    test_data['Predicted_TAG'] = [str(tags) for tags in y_pred]
    test_data.to_csv('ner_tarak_test_predictions.csv', index=False)
    print("Predictions saved to 'ner_tarak_test_predictions.csv'")