import torch
import os
import matplotlib.pyplot as plt

def save_results(gen, device, epoch, results_dir):
    gen.eval()
    with torch.no_grad():
        noise = torch.randn(8, 128, device=device)
        # 8 combinazioni binarie per i 3 attributi
        test_labels = torch.tensor([[float(i>>2&1), float(i>>1&1), float(i&1)] for i in range(8)], device=device)
        gen_imgs = gen(noise, test_labels)
        gen_imgs = (gen_imgs * 0.5 + 0.5).cpu().permute(0, 2, 3, 1).numpy()
        
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        for i, ax in enumerate(axes.flatten()):
            ax.imshow(gen_imgs[i])
            ax.set_title(f"M:{int(test_labels[i,0])} S:{int(test_labels[i,1])} Y:{int(test_labels[i,2])}", fontsize=8)
            ax.axis('off')
        plt.savefig(os.path.join(results_dir, f"epoch_{epoch}.png"))
        plt.close()
    gen.train()