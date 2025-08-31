import sys
import numpy as np
import os
import pickle as pkl

import torch
import copy
from torch import optim
from torchvision import transforms
from sklearn import metrics

# 导入集成了SimCLR的ViT模型
from ViT_models_DLSTM_SimCLR import ViT_ImageNet_pretrained_no_meteo_with_SimCLR, ViT_ImageNet_pretrained_joint_meteo_with_SimCLR
from supervised_utils_more import eval_stat, plot_result, calculateSpatial, spatialRPlot, plot_all
from supervised_utils_more import getTestStations
from supervised_utils_more import loadRTandRFModel, predictWithRF
from supervised_utils_more import initializeCNNdata
from train_test_utils_more import run_with_regular_loss

# 设置随机种子，确保每次运行的结果一致
np.random.seed(2020)
torch.manual_seed(2020)
torch.cuda.manual_seed(2020)
torch.cuda.manual_seed_all(2020)
torch.backends.cudnn.deterministic = True


def run_supervised_randomly_initialized(requires_meteo=False, train_stations=-1, lr=5e-8):
    root_dir = '../../data/Beijing_labeled.pkl'
    img_transform = transforms.ToTensor()
    holdout = ['25', '26', '27', '28', '29', '30', '31', '32', '33', '34']
    test_stations = getTestStations(root_dir, holdout=holdout)
    batch_size = 4
    fig_size = 500
    scale_factor = 0.95
    scaler = None

    # 构建随机树嵌入和随机森林模型
    if requires_meteo:
        rt_dir = '../../rt_rf_checkpoint/rt_model_Beijing.pkl'
        rf_dir = '../../rt_rf_checkpoint/ML_RF_singlemet_Beijing.pkl'
        rt_model, rf_model, meteo_transformed_train, PM_train, meteo_transformed_test, PM_test = loadRTandRFModel(
            root_dir, rt_dir, rf_dir, holdout)
        y_train_pred_rf, y_test_pred_rf = predictWithRF(rf_model, meteo_transformed_train, meteo_transformed_test)

    # 初始化数据加载器
    if requires_meteo:
        train_loader, train_loader_for_test, test_loader, transformed_meteo_dim = initializeCNNdata(root_dir,
                                                                                                    img_transform,
                                                                                                    batch_size,
                                                                                                    holdout=holdout,
                                                                                                    train_stations=train_stations,
                                                                                                    requires_meteo=True,
                                                                                                    rt_model=rt_model,
                                                                                                    rf_train=y_train_pred_rf,
                                                                                                    rf_test=y_test_pred_rf)
    else:
        train_loader, train_loader_for_test, test_loader, scaler = initializeCNNdata(root_dir, img_transform,
                                                                                     batch_size,
                                                                                     train_stations=train_stations,
                                                                                     holdout=holdout,
                                                                                     requires_meteo=False,
                                                                                     normalized=False)
    # 可视化随机森林的预测
    if requires_meteo:
        Rsquared, pvalue, Rsquared_pearson, pvalue_pearson = eval_stat(y_train_pred_rf, PM_train)
        plot_result(y_train_pred_rf, PM_train, Rsquared, pvalue, Rsquared_pearson, pvalue_pearson, plot_label='train',
                    save=True,
                    fig_name='PM2.5_RF_train_train_stations_' + str(train_stations), lower_bound=0,
                    upper_bound=fig_size)
        Rsquared, pvalue, Rsquared_pearson, pvalue_pearson = eval_stat(y_test_pred_rf, PM_test)
        spatial_R_rf, spatial_rmse_rf, station_avg_rf_pred, station_avg_rf = calculateSpatial(y_test_pred_rf, PM_test,
                                                                                              test_stations)
        plot_result(y_test_pred_rf, PM_test, Rsquared, pvalue, Rsquared_pearson, pvalue_pearson, plot_label='test',
                    save=True,
                    fig_name='PM2.5_RF_test_train_stations_' + str(train_stations), lower_bound=0, upper_bound=fig_size,
                    spatial_R=spatial_R_rf)
        spatialRPlot('dodgerblue', station_avg_rf, station_avg_rf_pred, plot_label='test', save=True,
                     fig_name='PM2.5_RF_test_spatial_R_train_stations_' + str(train_stations))

    # 运行监督学习
    max_epochs = 500
    early_stopping_threshold = 20
    early_stopping_metric = 'spatial_rmse'
    encoder_name = 'ViT_BLSTM_improve_random_initialization'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 根据是否使用气象数据，选择不同的模型
    if requires_meteo:
        model = ViT_ImageNet_pretrained_joint_meteo_with_SimCLR(
            transformed_meteo_dim,
            pretrained=False,
            backbone='vit_base_patch16_224',  # 请确保 backbone 与您的模型匹配
            lstm_hidden_size=256,
            lstm_num_layers=2  # 设置为双层 LSTM
        ).to(device)
    else:
        model = ViT_ImageNet_pretrained_no_meteo_with_SimCLR(
            pretrained=False,
            backbone='vit_base_patch16_224',  # 请确保 backbone 与您的模型匹配
            lstm_hidden_size=256,
            lstm_num_layers=2  # 设置为双层 LSTM
        ).to(device)

    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.6, weight_decay=0.1)
    # optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.01, 0.01), weight_decay=0.1)
    gamma = 0.005
    exp_func = lambda epoch: np.exp(-gamma * epoch)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=exp_func)

    # 训练并计算模型的表现
    if requires_meteo:
        y_train_pred, y_train, y_test_pred, y_test, loss_train, loss_test, spatial_R_test, spatial_rmse_test, current_epochs = run_with_regular_loss(
            model, optimizer, device, train_loader, train_loader_for_test, test_loader,
            encoder_name=encoder_name,
            max_epochs=max_epochs,
            save_model=False,
            lr_scheduler=scheduler,
            early_stopping_threshold=early_stopping_threshold,
            early_stopping_metric=early_stopping_metric,
            requires_meteo=True,
            scale_factor=scale_factor,
            test_stations=test_stations
        )
    else:
        y_train_pred, y_train, y_test_pred, y_test, loss_train, loss_test, spatial_R_test, spatial_rmse_test, current_epochs = run_with_regular_loss(
            model, optimizer, device, train_loader, train_loader_for_test, test_loader,
            encoder_name=encoder_name,
            max_epochs=max_epochs,
            save_model=False,
            # lr_scheduler=scheduler,
            early_stopping_threshold=early_stopping_threshold,
            early_stopping_metric=early_stopping_metric,
            requires_meteo=False,
            test_stations=test_stations,
            scaler=scaler
        )

    # 如果存在scaler，则反向转换预测和真实值
    if scaler is not None:
        y_train_pred, y_train = scaler.inverse_transform(y_train_pred), scaler.inverse_transform(y_train)
        y_test_pred, y_test = scaler.inverse_transform(y_test_pred), scaler.inverse_transform(y_test)

    # 计算空间皮尔逊相关系数
    spatial_R, spatial_rmse, station_avg_pred, station_avg = calculateSpatial(y_test_pred, y_test, test_stations)

    # 保存空间统计结果
    result_stats = {'RMSE': np.sqrt(metrics.mean_squared_error(y_test, y_test_pred)), 'Spatial_R': spatial_R,
                    'Spatial_RMSE': spatial_rmse}
    result_path = './model_results/results_randomly_initialized.pkl'
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'ab') as fp:
        pkl.dump(result_stats, fp)

    # 可视化并保存结果
    if requires_meteo:
        plot_all(current_epochs, encoder_name, fig_size, loss_train, loss_test, y_train_pred, y_train,
                 y_test_pred, y_test, station_avg_pred, station_avg, spatial_R, spatial_R_test, spatial_rmse_test,
                 train_stations=train_stations, line_range=[0, 50])
    else:
        plot_all(current_epochs, encoder_name, fig_size, loss_train, loss_test, y_train_pred, y_train,
                 y_test_pred, y_test, station_avg_pred, station_avg, spatial_R, train_stations=train_stations,
                 line_range=[0, 100])


def cli_main():
    stations_num = [1, 5, 10, 15, 20, 25]

    lrs_no_meteo = [1e-6, 5e-7, 3e-7, 2e-7, 1.5e-7, 1e-7]  # ViT_BLSTM_improve
    lrs_meteo = []  # ViT_BLSTM_improve
    for i in range(len(stations_num)):
        # run_supervised_randomly_initialized(requires_meteo=True, train_stations=stations_num[i], lr=lrs_meteo[i])
        run_supervised_randomly_initialized(requires_meteo=False, train_stations=stations_num[i], lr=lrs_no_meteo[i])


if __name__ == '__main__':
    cli_main()
