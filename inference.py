import torch

def predict(chunck,model):
    chunck = chunck.to(model.device)
    
    with torch.no_grad():
        logits = model(chunck)
        probs = torch.softmax(logits,dim=1) #for debuging
        pred = logits.argmax(dim=1).item()

    return pred