"""Code for HW1 Problem 4: for Author Attribution with Naive Bayes."""
import argparse
from collections import Counter, defaultdict
import sys
from tqdm import tqdm

import numpy as np

OPTS = None

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--laplace-lambda', '-l', type=float)
    parser.add_argument('--evaluation-set', '-e', choices=['dev', 'test', 'newbooks'])
    parser.add_argument('--analyze-counts', '-a', action='store_true')
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()

def read_data(filename):
    dataset = []
    with open(filename, encoding="utf8") as f:
        for line in f:
            label, book, passage = line.strip().split('\t')
            dataset.append((passage.split(' '), label))
    return dataset

def get_vocabulary(dataset):
    return list(set(word for (words, label) in dataset for word in words))

def get_label_counts(train_data):
    """Count the number of examples with each label in the dataset.

    We will use a Counter object from the python collections library.
    A Counter is essentially a dictionary with a "default value" of 0
    for any key that hasn't been inserted into the dictionary.

    Args:
        train_data: A list of (words, label) pairs, where words is a list of str
    Returns:
        A Counter object mapping each label to a count.
    """
    label_counts = Counter()
    ### BEGIN_SOLUTION 4a
    for i in range(len(train_data)):
        label_counts[train_data[i][1]] += 1
    ### END_SOLUTION 4a
    return label_counts

def get_word_counts(train_data):
    """Count occurrences of every word with every label in the dataset.

    We will create a separate Counter object for each label.
    To do this easily, we create a defaultdict(Counter),
    which is a dictionary that will create a new Counter object whenever
    we query it with a key that isn't in the dictionary.

    Args:
        train_data: A list of (words, label) pairs, where words is a list of str
    Returns:
        A defaultdict of Counter's called word_counts where
        word_counts[label][word] is the number of times that word appears
        in an example with that label
    """
    word_counts = defaultdict(Counter)
    ### BEGIN_SOLUTION 4a
    for i in range(len(train_data)):
        for word in train_data[i][0]:
            word_counts[train_data[i][1]][word] += 1
    ### END_SOLUTION 4a
    return word_counts

def predict(words, label_counts, word_counts, vocabulary, laplace_lambda):
    """Return the most likely label given the label_counts and word_counts.

    Args:
        words: List of words for the current input.
        label_counts: Counts for each label in the training data
        word_counts: Counts for each (label, word) pair in the training data
        vocabulary: List of all words in the vocabulary
        laplace_lambda: The lambda parameter for Laplace smoothing
    Returns:
        The most likely label for the given input words.
    """
    labels = list(label_counts.keys())  # A list of all the labels
    ### BEGIN_SOLUTION 4a
    totalExamples = sum(label_counts.values())
    bestScore = float("-inf")
    bestLabel = None

    for label in labels:
        priorP = label_counts[label] / totalExamples
        score = np.log(priorP)
        totalWords = sum(word_counts[label].values())

        for word in words:
            wordFreq = word_counts[label][word]
            conditionalP = (wordFreq + laplace_lambda) / (totalWords + len(vocabulary) * laplace_lambda)
            score += np.log(conditionalP)

        if score > bestScore:
            bestScore = score
            bestLabel = label

    return bestLabel
    ### END_SOLUTION 4a

def evaluate(label_counts, word_counts, vocabulary, dataset, name, laplace_lambda, print_confusion_matrix=False):
    num_correct = 0
    confusion_counts = Counter()
    for words, label in tqdm(dataset, desc=f'Evaluating on {name}'):
        pred_label = predict(words, label_counts, word_counts, vocabulary, laplace_lambda)
        confusion_counts[(label, pred_label)] += 1
        if pred_label == label:
            num_correct += 1
    accuracy = 100 * num_correct / len(dataset)
    print(f'{name} accuracy: {num_correct}/{len(dataset)} = {accuracy:.3f}%')
    if print_confusion_matrix:
        print(''.join(['actual\\predicted'] + [label.rjust(12) for label in label_counts]))
        for true_label in label_counts:
            print(''.join([true_label.rjust(16)] + [
                    str(confusion_counts[true_label, pred_label]).rjust(12)
                    for pred_label in label_counts]))

def analyze_counts(label_counts, word_counts, vocabulary, laplace_lambda):
    """Analyze the word counts to identify the most predictive features.

    For each label, print out the top ten words that are most indictaive of the label.
    There are multiple valid ways to define what "most indicative" means.
    Our definition is that if you treat the single word as the input x,
    find the words with largest p(y=label | x).

    The print steps are provided. You only have to compute the defaultdict "p_label_given_word".
    The key of the defaultdict is the label, and the value of the defaultdict is a list of
    probabilities p(y=label | x) of each single word x.

    Args:
        label_counts: Counts for each label in the training data
        word_counts: Counts for each (label, word) pair in the training data
        vocabulary: List of all words in the vocabulary
        laplace_lambda: The lambda parameter for Laplace smoothing
    """
    labels = list(label_counts.keys())  # A list of all the labels
    p_label_given_word = defaultdict(list)
    ### BEGIN_SOLUTION 4b
    totalExamples = sum(label_counts.values())

    for targetLabel in labels:
        labelP = label_counts[targetLabel] / totalExamples
        totalWords = sum(word_counts[targetLabel].values())

        for word in vocabulary:
            wordP = (word_counts[targetLabel][word] + laplace_lambda) / (totalWords + len(vocabulary) * laplace_lambda)
            numerator = labelP * wordP 
            denom = 0

            for label in labels:
                labelPi = label_counts[label] / totalExamples
                wordPi = (word_counts[label][word] + laplace_lambda) / (sum(word_counts[label].values()) + len(vocabulary) * laplace_lambda)
                denom += labelPi * wordPi

            postP = numerator / denom
            p_label_given_word[targetLabel].append((word, postP))
    ### END_SOLUTION 4b

    for label in labels:
        print(f'Label {label}')
        p_label_given_word[label] = [(word, p) for word, p in p_label_given_word[label] if word[0].lower() >= 'a' and word[0].lower() <= 'z']
        sorted_scores = sorted(p_label_given_word[label], key=lambda x: (-x[1], x[0]))
        for word, p in sorted_scores[:10]:
            print(f'    {word}: {p:.3f}')


def main():
    train_data = read_data('train.tsv')
    dev_data = read_data('dev.tsv')
    test_data = read_data('test.tsv')
    newbooks_data = read_data('newbooks.tsv')

    vocabulary = get_vocabulary(train_data)  # The set of words present in the training data
    label_counts = get_label_counts(train_data)
    word_counts = get_word_counts(train_data)
    if OPTS.analyze_counts:
        analyze_counts(label_counts, word_counts, vocabulary, OPTS.laplace_lambda)
    evaluate(label_counts, word_counts, vocabulary, train_data, 'train', OPTS.laplace_lambda)
    if OPTS.evaluation_set == 'dev':
        evaluate(label_counts, word_counts, vocabulary, dev_data, 'dev', OPTS.laplace_lambda, print_confusion_matrix=True)
    elif OPTS.evaluation_set == 'test':
        evaluate(label_counts, word_counts, vocabulary, test_data, 'test', OPTS.laplace_lambda, print_confusion_matrix=True)
    elif OPTS.evaluation_set == 'newbooks':
        evaluate(label_counts, word_counts, vocabulary, newbooks_data, 'newbooks', OPTS.laplace_lambda, print_confusion_matrix=True)

if __name__ == '__main__':
    OPTS = parse_args()
    main()

