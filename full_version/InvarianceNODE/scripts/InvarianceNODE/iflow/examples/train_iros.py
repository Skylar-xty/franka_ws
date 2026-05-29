import os, sys
import torch
import torch.optim as optim
from iflow.dataset import iros_dataset
from torch.utils.data import DataLoader
from iflow.utils import makedirs
from iflow import model
from iflow.trainers import cycle_dynamics_train
from iflow.utils.generic import to_torch
import numpy as np
from iflow.visualization import visualize_vector_field, visualize_2d_generated_trj, save_vector_field
from iflow.test_measures.log_likelihood import cycle_log_likelihood


percentage = .99
batch_size = 100
depth = 15
## optimization ##
lr = 0.001
weight_decay = 0.
## training variables ##
nr_epochs = 1000
filename = 'RShape'
save_folder = 'experiments'

dir_save = os.path.join(os.path.dirname(__file__),save_folder)
makedirs(dir_save)

######### GPU/ CPU #############
#device = torch.device('cuda:' + str(args.gpu) if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')

#### Invertible Flow model #####
def main_layer(dim):
    return  model.ResNetCouplingLayer(dim)


def create_flow_seq(dim, depth):
    chain = []
    for i in range(depth):
        chain.append(main_layer(dim))
        chain.append(model.RandomPermutation(dim))
        chain.append(model.LULinear(dim))
    chain.append(main_layer(dim))
    return model.SequentialFlow(chain)


if __name__ == '__main__':
    ########## Data Loading #########
    data = iros_dataset.IROS(filename=filename)
    dim = data.dim
    T_period = (2*np.pi)/data.w
    params = {'batch_size': batch_size, 'shuffle': True}
    dataloader = DataLoader(data.dataset, **params)
    ######### Model #########
    lsd = model.LinearLimitCycle(dim, device, dt=data.dt, T_period=T_period)
    flow = create_flow_seq(dim, depth)
    iflow = model.ContinuousDynamicFlow(dynamics=lsd, model=flow, dim=dim).to(device)

    ########## Checkpoint helper (mirror train_lasa.py) ################
    ckpt_dir = os.path.join(os.path.dirname(__file__), 'checkpoints', filename)
    makedirs(ckpt_dir)
    def save_ckpt(path, epoch):
        torch.save({
            'epoch': epoch,
            'state_dict': iflow.state_dict(),
            'config': {
                'dim': dim,
                'depth': depth,
                'dt': data.dt,
                'T_period': T_period,
                'filename': filename,
                'flow': 'resnet',
                'dynamics': 'linear_limit_cycle',
            },
            'data_norm': {
                'mean': data.mean if hasattr(data, 'mean') else None,
                'std':  data.std  if hasattr(data, 'std')  else None,
            },
            'cycle': {'w': data.w},
        }, path)

    ########## Optimization ################
    params = list(flow.parameters()) + list(lsd.parameters())
    optimizer = optim.Adamax(params, lr = lr, weight_decay= weight_decay)
    #######################################
    import time, sys
    LOG_EVERY = 1     # print one line per epoch
    VIZ_EVERY = 10    # heavier validation (vector-field PNG, log-lik) every N epochs

    print(f'Training {filename}: {nr_epochs} epochs, '
          f'depth={depth}, batch={batch_size}, lr={lr}', flush=True)
    print(f'  ckpt_dir = {ckpt_dir}', flush=True)
    print(f'  viz_dir  = {dir_save}', flush=True)
    t0 = time.time()
    ema_loss = None

    for i in range(nr_epochs):
        ## Training ##
        ep_loss_sum = 0.0
        ep_n = 0
        for local_x, local_y in dataloader:
            dataloader.dataset.set_step()
            optimizer.zero_grad()
            loss = cycle_dynamics_train(iflow, local_x, local_y)
            loss.backward(retain_graph=True)
            optimizer.step()
            ep_loss_sum += float(loss.item())
            ep_n += 1
        ep_loss = ep_loss_sum / max(ep_n, 1)
        ema_loss = ep_loss if ema_loss is None else 0.9 * ema_loss + 0.1 * ep_loss
        elapsed = time.time() - t0
        eta = elapsed / max(i + 1, 1) * (nr_epochs - i - 1)

        if (i % LOG_EVERY) == 0:
            print(f'  epoch {i:4d}/{nr_epochs}   loss={ep_loss:8.4f}  '
                  f'ema={ema_loss:8.4f}   elapsed={elapsed/60:6.1f}min   '
                  f'eta={eta/60:6.1f}min', flush=True)

        ## Validation ##
        if (i % VIZ_EVERY) == 0:
            with torch.no_grad():
                iflow.eval()
                step = 20
                trj = data.train_data[0]
                trj_x0 = to_torch(trj[:-step, :], device)
                trj_x1 = to_torch(trj[step:, :], device)
                phase = to_torch(data.train_phase_data[0][:-step], device)
                cycle_log_likelihood(trj_x0, trj_x1, phase, step, iflow, device)

                fig_name = filename + str(i) + '.png'
                save_filename = os.path.join(dir_save, fig_name)
                save_vector_field(data.train_data, iflow, device,
                                  save_fig=save_filename)

                save_ckpt(os.path.join(ckpt_dir, 'latest.pt'), epoch=i)
                if i % 100 == 0:
                    save_ckpt(os.path.join(ckpt_dir, f'epoch{i:04d}.pt'),
                              epoch=i)
                iflow.train()

    save_ckpt(os.path.join(ckpt_dir, 'final.pt'), epoch=nr_epochs - 1)
    print(f'Saved final checkpoint to {os.path.join(ckpt_dir, "final.pt")}',
          flush=True)












