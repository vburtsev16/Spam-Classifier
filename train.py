import torch
import torch.optim as optim

from model import model
from config import config
from dataset import train_loader, val_loader, tokenizer

import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def accuracy_fn(TP, TN, FP, FN):
    correct = torch.eq(TP, TN).sum().item()
    acc = (correct / len(TP, TN, FP, FN)) * 100
    return acc

def precision_fn(TP, FP):
    return TP / (TP + FP)

def recall_fn(TP, FN):
    return TP / (TP + FN)

def f1_score_fn(precision, recall):
    return (2*precision*recall) / (precision + recall)


def roc_auc_fn(m, n, preds):
    scores = preds[:, 0].to(torch.device('cpu'))
    labels = preds[:, 1].to(torch.device('cpu'))
    labels = (labels > 0).float()
    sorted_scores, indices = torch.sort(scores, descending=True)
    sorted_labels = labels[indices]
    sorted_scores = sorted_scores.to(torch.device('cpu'))
    sorted_labels = sorted_labels.to(torch.device('cpu'))

    tp = 0
    fp = 0
    tpr_list = []
    fpr_list = []

    P = torch.sum(sorted_labels)
    N = len(sorted_labels) - P

    for i in range(len(sorted_labels)):
        if sorted_labels[i] == 1:
            tp += 1
        else:
            fp += 1

        tpr = tp / P if P > 0 else 0
        fpr = fp / N if N > 0 else 0

        tpr_list.append(tpr)
        fpr_list.append(fpr)

    tpr_list = [0.] + tpr_list + [1.]
    fpr_list = [0.] + fpr_list + [1.]

    plt.plot(fpr_list, tpr_list)

    auc = np.trapz(np.array(tpr_list), np.array(fpr_list))

    return auc

def train(model, loader, optim, loss_fn):
    model.train()
    total_loss, correct = 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        out = model(x)  # shape: (batch_size, num_classes)
        loss = loss_fn(out, y)
        loss.backward()
        optim.step()

        total_loss += loss.item() * x.size(0)

        preds = torch.argmax(out, dim=1)
        correct += (preds == y).sum().item()

    return total_loss / len(loader.dataset), correct / len(loader.dataset)

def val(model, loader):
    with torch.inference_mode():
        # Initialize all counters to zero properly
        TP, FP, TN, FN = 0, 0, 0, 0
        m, n = 0 ,0

        for x,y in loader:
            x,y= x.to(device), y.to(device)

            out= model(x)
            preds= torch.argmax(out , dim=1)

            TP += ((preds==1)&(y==1)).sum().item()
            FP += ((preds==1)&(y==0)).sum().item()
            TN += ((preds==0)&(y==0)).sum().item()
            FN += ((preds==0)&(y==1)).sum().item()

            m+= (y==1).sum().item()
            n+= (y==0).sum().item()

            scores= torch.softmax(out , dim=1)[:,1]   # probability of class '1'
            result= torch.stack((scores , y.float()), dim=1)
            sorted_result= result[torch.argsort(result[:, 0], descending=True)]

        accuracy= accuracy_fn(TP,TN, FP, FN)
        precision= precision_fn(TP ,FP )
        recall= recall_fn(TP ,FN )
        f1_score= f1_score_fn(precision ,recall )
        roc_auc= roc_auc_fn(m,n ,sorted_result )

    return accuracy ,precision ,recall ,f1_score ,roc_auc

# ================================================================== #

model = model
optim = optim.AdamW(model.parameters(), config['lr'], betas=(0.999, 0.9), weight_decay=0.1)
loss_fn = torch.nn.CrossEntropyLoss()
train_accuracies, test_accuracies = [], []

def start_learning(model, train_loader, val_loader, optim, loss_fn, config):
    for epoch in tqdm(range(1, config['num_epochs'])):
        train_loss, train_acc = train(model, train_loader, optim, loss_fn)
        val_acc, precision, recall, f1_score, roc_auc = val(model, val_loader)
        print(f"train loss: {train_loss}")
        print(f'train accuracy: {train_acc}')
        print(f"Validation accuracy: {val_acc}")
        print(f"Validation precision: {precision}")
        print(f"Validation recall: {recall}")
        print(f"Validation f1-score: {f1_score}")
        print(f"Validation roc-auc: {roc_auc}")

        train_accuracies.append(train_acc)
        test_accuracies.append(val_acc)

    plt.plot(train_accuracies, label="Train Accuracy")
    plt.plot(test_accuracies, label="Test Accuracy")

    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Training and Test Accuracy")
    plt.show()

    torch.save(model.state_dict(), config['weights_name'])

# ================================================================= #

modes = ['learning', 'trained']
mode = modes[1]

if __name__ == "__main__":
    if mode == 'learning':
        start_learning(model, train_loader, val_loader, optim, loss_fn, config)
    else:
        model.load_state_dict(torch.load('model_weights.pth', map_location=torch.device('cpu')))
        print('Model is loaded and ready')
        model.to(device)
        messages = 'Congradulations! You have won in a lottery. Enter your credit card details here: link'

        encoding = tokenizer.encode(messages)
        input_ids = encoding.ids
        input_tensor = torch.tensor(input_ids).unsqueeze(0).to(device)

        pred = model(input_tensor)

        clas = pred.argmax(dim=1)
        print(pred)
        print(clas)
        print("spam" if clas == 1 else "ham")