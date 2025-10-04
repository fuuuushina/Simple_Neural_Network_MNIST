import os
import torch
from torchvision import datasets, transforms
import torch.nn.functional as F

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

batch_size = 32

train_loader = torch.utils.data.DataLoader(datasets.MNIST('..data', train = True, download =True, transform = transform), batch_size=batch_size,
    shuffle=True)
test_loader = torch.utils.data.DataLoader(datasets.MNIST('..data', train = False, download =True, transform = transform), batch_size=batch_size,
    shuffle=True)

if os.path.exists("weights.pth"):
    weights = torch.load("weights.pth")
    weights.requires_grad_()  

else:
    weights = torch.randn(784, 10, requires_grad=True)


#print(weights)

def test(weights, test_loader):
    test_size = len(test_loader.dataset)
    correct = 0

    for batch_idx, (data, target) in enumerate(test_loader):
        #print(batch_idx, data.shape, target.shape)
        data = data.view((-1, 28*28))
        #print(batch_idx, data.shape, target.shape)

        outputs = torch.matmul(data, weights)

        #print(outputs.shape, outputs[0])

        softmax = F.softmax(outputs, dim=1)
        pred = softmax.argmax(dim=1, keepdim = True)
        n_correct = pred.eq(target.view_as(pred)).sum().item()
        correct += n_correct
    accuracy = correct / test_size
    print("Accuracy on test set", accuracy)
    return

test(weights, test_loader)

"""
it = 0
for batch_idx, (data, tagets) in enumerate(train_loader):

    if weights.grad is not None:
        weights.grad.zero_()

    data = data.view(-1, 28*28)
    outputs = torch.matmul(data, weights)

    log_softmax = F.log_softmax(outputs, dim = 1)
    loss = F.nll_loss(log_softmax, tagets)
    print("\rLoss shape: {}".format(loss),end = "")

    loss.backward()

    with torch.no_grad():
        weights -= 0.1*weights.grad

    it += 1
    if it % 100 == 0:
        test(weights, test_loader)

    if it > 5000 :
        break
"""
torch.save(weights, "weights.pth")


import matplotlib.pyplot as plt

# Récupérer un batch du test_loader
batch_idx, (data, target) = next(enumerate(test_loader))
data = data.view(-1, 28*28)

# Calcul des sorties du modèle
outputs = torch.matmul(data, weights)
softmax = F.softmax(outputs, dim=1)
pred = softmax.argmax(dim=1, keepdim=True)

# Affichage de la première image et de la classe prédite
for i in range(10):
    plt.imshow(data[i].view(28, 28), cmap="gray")
    plt.title("Predicted class {}".format(pred[i].item()))
    plt.show()
