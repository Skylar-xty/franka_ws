import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import FormatStrFormatter
from scipy.spatial.transform import Rotation as R
import random

from . import quat_tools


# font = {'family' : 'Times New Roman',
#          'size'   : 18
#          }
# mpl.rc('font', **font)


def plot_ds(q_train, q_test, q_att):
    """ Plot the DS in 3-D tangent space at q_att.

    ``q_train`` may be either a flat list of Rotation objects (scatter, original
    behaviour) or a *nested* list -- ``list[list[R]]``, one inner list per
    demonstration. In the nested case each demo is drawn as its own grey line
    so the per-trajectory shape is preserved.
    """

    q_test_att  = quat_tools.riem_log(q_att, q_test)
    q_test_3d   = quat_tools.map(q_att, q_test_att)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(projection='3d')

    # Detect nested-list input (list of lists of Rotations) vs flat list.
    is_nested = (
        len(q_train) > 0
        and isinstance(q_train[0], (list, tuple))
    )
    if is_nested:
        for l, traj in enumerate(q_train):
            traj_att = quat_tools.riem_log(q_att, traj)
            traj_3d  = quat_tools.map(q_att, traj_att)
            ax.plot(traj_3d[:, 0], traj_3d[:, 1], traj_3d[:, 2],
                    color='0.55', linewidth=1.2, alpha=0.75,
                    label="Demonstration" if l == 0 else None)
    else:
        q_train_att = quat_tools.riem_log(q_att, q_train)
        q_train_3d  = quat_tools.map(q_att, q_train_att)
        ax.scatter(q_train_3d[:, 0], q_train_3d[:, 1], q_train_3d[:, 2],
                   color='0.55', s=2, alpha=0.5, label="Demonstration")

    ax.plot(q_test_3d[:, 0], q_test_3d[:, 1], q_test_3d[:, 2],
            color='b', linewidth=3, label="Reproduction")

    ax.set_xlabel(r'$\xi_1$', fontsize=38, labelpad=20)
    ax.set_ylabel(r'$\xi_2$', fontsize=38, labelpad=20)
    ax.set_zlabel(r'$\xi_3$', fontsize=38, labelpad=20)
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.tick_params(axis='z', which='major', pad=15)
    ax.axis('equal')
    ax.view_init(elev=30, azim=-20)
    ax.legend(loc='best', fontsize=12)




def plot_traj(q_train, q_test=None, q_mod=None, q_mod_idx=None):
    """ Quaternion components over time. Demonstrations drawn in grey, simulated
    reproduction (if given) overlaid in per-component colours."""

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot()
    colors = ['lightsalmon', 'red', 'peru', 'maroon']
    component_names = ['$q_x$', '$q_y$', '$q_z$', '$q_w$']
    for l in range(len(q_train)):
        q_l = np.array([q.as_quat() for q in q_train[l]])
        for k in range(4):
            ax.plot(q_l[:, k], linewidth=1, color='0.55', alpha=0.45,
                    label="Demonstrations" if (l == 0 and k == 0) else None)

    if q_test is not None:
        q_l = np.array([q.as_quat() for q in q_test])
        for k in range(4):
            ax.plot(q_l[:, k], linewidth=2.5, color=colors[k], alpha=1.0,
                    label=f"Reproduction {component_names[k]}")

    if q_mod is not None and q_mod_idx is not None:
        q_mod = q_mod.as_quat()
        for k in range(4):
            ax.scatter(q_mod_idx, q_mod[k], color='red')

    ax.legend(loc='best', fontsize=10)
        






def plot_omega(omega_test):

    # omega_test = np.vstack(omega_test)
    M, N = omega_test.shape
    fig, axs = plt.subplots(3, 1, figsize=(12, 8))

    colors = ["r", "g", "b", "k", 'c', 'm', 'y', 'crimson', 'lime'] + [
    "#" + ''.join([random.choice('0123456789ABCDEF') for j in range(6)]) for i in range(200)]

    for k in range(3):
        axs[k].scatter(np.arange(M), omega_test[:, k], s=5, color=colors[k])
        # axs[k].set_ylim([0, 1])



def plot_gamma(gamma_arr, **argv):

    M, K = gamma_arr.shape

    fig, axs = plt.subplots(K, 1, figsize=(12, 8))

    colors = ["r", "g", "b", "k", 'c', 'm', 'y', 'crimson', 'lime'] + [
    "#" + ''.join([random.choice('0123456789ABCDEF') for j in range(6)]) for i in range(200)]

    for k in range(K):
        axs[k].scatter(np.arange(M), gamma_arr[:, k], s=5, color=colors[k])
        axs[k].set_ylim([0, 1])
    
    if "title" in argv:
        axs[0].set_title(argv["title"])
    else:
        axs[0].set_title(r"$\gamma(\cdot)$ over Time")



def plot_gmm(p_in, gmm):
    
    label = gmm.assignment_arr
    K     = gmm.K

    colors = ["r", "g", "b", "k", 'c', 'm', 'y', 'crimson', 'lime'] + [
    "#" + ''.join([random.choice('0123456789ABCDEF') for j in range(6)]) for i in range(200)]

    color_mapping = np.take(colors, label)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(projection='3d')

    ax.scatter(p_in[:, 0], p_in[:, 1], p_in[:, 2], 'o', color=color_mapping[:], s=1, alpha=0.4, label="Demonstration")

    colors = ("#FF6666", "#005533", "#1199EE")  # Colorblind-safe RGB

    x_min, x_max = ax.get_xlim()
    scale = (x_max - x_min)/4
    for k in range(K):
        label_k =np.where(label == k)[0]
        p_in_k = p_in[label_k, :]
        loc = np.mean(p_in_k, axis=0)

        ax.text(loc[0], loc[1], loc[2]+0.03, str(k+1), fontsize=20)

        r = gmm.gaussian_list[k]["mu"]
        for j, (axis, c) in enumerate(zip((ax.xaxis, ax.yaxis, ax.zaxis), colors)):
            line = np.zeros((2, 3))
            line[1, j] = scale
            line_rot = r.apply(line)
            line_plot = line_rot + loc
            ax.plot(line_plot[:, 0], line_plot[:, 1], line_plot[:, 2], c, linewidth=1)



    ax.axis('equal')
    ax.set_xlabel(r'$\xi_1$', labelpad=20)
    ax.set_ylabel(r'$\xi_2$', labelpad=20)
    ax.set_zlabel(r'$\xi_3$', labelpad=20)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))


