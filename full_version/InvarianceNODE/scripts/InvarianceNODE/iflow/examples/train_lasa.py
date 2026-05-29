import os, sys, time
import torch
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from iflow.dataset import lasa_dataset
from torch.utils.data import DataLoader
from iflow import model
from iflow.trainers import goto_dynamics_train
from iflow.utils import to_numpy, to_torch
from iflow.visualization import visualize_latent_distribution, visualize_latent_trj_2d, visualize_vector_field, visualize_2d_generated_trj
from iflow.test_measures import log_likelihood, iros_evaluation


percentage = .99
batch_size = 100
depth = 10
## optimization ##
lr = 0.001
weight_decay = 0.
## training variables ##
nr_epochs = 1000
## filename ##
filename = 'Sshape'

######### GPU/ CPU #############
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

#### Invertible Flow model #####
def main_layer(dim):
    return  model.CouplingLayer(dim)


def create_flow_seq(dim, depth):
    chain = []
    for i in range(depth):
        chain.append(main_layer(dim))
        chain.append(model.RandomPermutation(dim))
        chain.append(model.LULinear(dim))
    chain.append(main_layer(dim))
    return model.SequentialFlow(chain)


if __name__ == '__main__':
    ########## Output dirs #########
    examples_dir = os.path.dirname(os.path.abspath(__file__))
    plots_dir = os.path.join(examples_dir, 'plots', filename)
    ckpt_dir = os.path.join(examples_dir, 'checkpoints', filename)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    ########## Data Loading #########
    data = lasa_dataset.LASA(filename = filename, device=device)
    dim = data.dim
    params = {'batch_size': batch_size, 'shuffle': True}
    dataloader = DataLoader(data.dataset, **params)
    ######### Model #########
    dynamics = model.TanhStochasticDynamics(dim, dt=0.01, T_to_stable=2.5)
    # dynamics = model.LinearStochasticDynamics(dim, dt=0.01, T_to_stable=2.5)
    dynamics_type = 'tanh'   # 'tanh' or 'linear' — recorded in checkpoint cfg
                               #   tanh:   f = Kv·tanh(Kp z), saturates → axis-aligned L-bends
                               #   linear: f = A z, smooth exponential decay (good for goto)
    flow = create_flow_seq(dim, depth)
    iflow = model.ContinuousDynamicFlow(dynamics=dynamics, model=flow, dim=dim).to(device)

    ########## Checkpoint helper ################
    def save_ckpt(path, epoch):
        torch.save({
            'epoch': epoch,
            'state_dict': iflow.state_dict(),
            'config': {
                'dim': dim,
                'depth': depth,
                'dt': 0.01,
                'T_to_stable': 2.5,
                'filename': filename,
                'dynamics': dynamics_type,
            },
            'data_norm': {
                'mean': data.mean,
                'std': data.std,
            },
        }, path)

    ########## Optimization ################
    params = list(flow.parameters()) + list(dynamics.parameters())
    optimizer = optim.Adamax(params, lr = lr, weight_decay= weight_decay)
    #######################################
    for i in range(nr_epochs):
        ## Training ##
        for local_x, local_y in dataloader:
            dataloader.dataset.set_step()
            optimizer.zero_grad()
            loss = goto_dynamics_train(iflow, local_x, local_y)
            loss.backward(retain_graph=True)
            optimizer.step()

        ## Validation ##
        if i%10 == 0:
            with torch.no_grad():
                iflow.eval()
                print(f'\n========== Epoch {i}/{nr_epochs} ==========')

                visualize_2d_generated_trj(data.train_data, iflow, device, fig_number=2)
                plt.figure(2).savefig(os.path.join(plots_dir, f'generated_trj_epoch{i:04d}.png'))
                visualize_latent_distribution(data.train_data, iflow, device, fig_number=1)
                plt.figure(1).savefig(os.path.join(plots_dir, f'latent_distribution_epoch{i:04d}.png'))
                visualize_vector_field(data.train_data, iflow, device, fig_number=3)
                plt.figure(3).savefig(os.path.join(plots_dir, f'vector_field_epoch{i:04d}.png'))
                visualize_latent_trj_2d(data.train_data, iflow, device, fig_number=4)
                plt.figure(4).savefig(os.path.join(plots_dir, f'latent_trj_2d_epoch{i:04d}.png'))
                iros_evaluation(data.train_data, iflow, device)

                ## Prepare Data ##
                step = 20
                trj = data.train_data[0]
                trj_x0 = to_torch(trj[:-step,:], device)
                trj_x1 = to_torch(trj[step:,:], device)
                log_likelihood(trj_x0, trj_x1, step, iflow, device)
                print('The Variance of the latent dynamics are: {}'.format(torch.exp(iflow.dynamics.log_var)))
                if hasattr(iflow.dynamics, 'Kv'):
                    print('The Velocity (Kv[0,0]) of the latent dynamics is: {}'.format(iflow.dynamics.Kv[0, 0]))
                elif hasattr(iflow.dynamics, 'A'):
                    print('The latent A matrix is:\n{}'.format(iflow.dynamics.A.detach().cpu().numpy()))

                save_ckpt(os.path.join(ckpt_dir, 'latest.pt'), epoch=i)
                if i % 100 == 0:
                    save_ckpt(os.path.join(ckpt_dir, f'epoch{i:04d}.pt'), epoch=i)
                iflow.train()

    save_ckpt(os.path.join(ckpt_dir, 'final.pt'), epoch=nr_epochs - 1)
    print(f'\nSaved final checkpoint to {os.path.join(ckpt_dir, "final.pt")}')












