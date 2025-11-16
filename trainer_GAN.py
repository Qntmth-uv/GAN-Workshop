import torch
from tqdm import tqdm
def train_GAN(GAN_model: torch.nn.Module, train_loader, epochs=500, device="cpu", lr:float = 0.0001):
    """Trainer fo the GAN Model (vanilla)"""
    
    #Pass the model to the given device and trin mode
    GAN_model.to(device)
    GAN_model.train()

    #Save the loss of the respective networks
    historic_loss_dis = []
    historic_loss_gen = []

    #Optimizer
    optimizer_dis = torch.optim.Adam(GAN_model.discriminator_net.parameters(), lr=lr)
    optimizer_gen = torch.optim.Adam(GAN_model.generator_net.parameters(), lr=lr)
    
    for epoch in range(epochs):
        total_loss_dis, total_loss_gen = 0, 0
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f'GAN Epoch {epoch}')
        
        for batch_idx, (data, _) in enumerate(progress_bar):

            #Pass the data into the device
            data = data.to(device)
            
            #Loss of the discrininator
            loss_dis = GAN_model.forward(data, mode = "discriminator")
            optimizer_dis.zero_grad()
            optimizer_gen.zero_grad()
            loss_dis.backward(retain_graph=True)

            #Loos Generator
            loss_gen = GAN_model.forward(data, mode="generator")
            optimizer_dis.zero_grad()
            optimizer_gen.zero_grad()
            loss_gen.backward(retain_graph=True)
            
            #Update information
            total_loss = loss_dis+loss_gen            
            total_loss_dis += loss_dis
            total_loss_gen += loss_gen

            progress_bar.set_postfix({
                'Total': f'{total_loss.item():.4f}',
                'DIS': f'{loss_dis.item():.4f}',
                'GEN': f'{loss_gen.item():.4f}'
            })

        #Save the information
        historic_loss_dis.append(total_loss_dis.item())
        historic_loss_gen.append(total_loss_gen.item())
        
        avg_loss = total_loss / len(train_loader)
        print(f"GAN Epoch {epoch+1}/{epochs}, Avg Loss: {avg_loss:.4f}")

    GAN_model.to("cpu")
    print("The historic loss of discrimination and generation has been returned, respectively.")
    return historic_loss_dis, historic_loss_gen