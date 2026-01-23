import torch
import os
import matplotlib.pyplot as plt

def save_results(gen, device, epoch, results_dir):
    gen.eval()
    with torch.no_grad():
        noise = torch.randn(8, 128, device=device)

        test_labels = torch.tensor([
            [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
            [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
        ]).float().to(device)

        gen_imgs = gen(noise, test_labels)
        gen_imgs = (gen_imgs * 0.5 + 0.5).cpu().permute(0, 2, 3, 1).numpy()
        
        _, axes = plt.subplots(2, 4, figsize=(12, 6))
        for i, ax in enumerate(axes.flatten()):
            ax.imshow(gen_imgs[i])
            ax.set_title(f"M:{int(test_labels[i,0])} S:{int(test_labels[i,1])} Y:{int(test_labels[i,2])}", fontsize=8)
            ax.axis('off')
        plt.savefig(os.path.join(results_dir, f"epoch_{epoch}.png"))
        plt.close()
    gen.train()