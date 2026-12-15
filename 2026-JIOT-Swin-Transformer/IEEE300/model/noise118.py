import numpy as np
import pandas as pd


class NoiseProcessor118:
    def __init__(self, voltage_snr=30, power_snr=25, enable_noise=True):
        """
        118节点数据噪声处理器

        参数:
            voltage_snr: 电压量测(相角/幅值)的目标SNR(dB)
            power_snr: 功率量测(注入/潮流)的目标SNR(dB)
            enable_noise: 是否启用加噪
        """
        self.voltage_snr = voltage_snr
        self.power_snr = power_snr
        self.enable_noise = enable_noise

    def _add_gaussian_noise(self, signal, snr_db):
        if not self.enable_noise:
            return signal
        signal_power = np.mean(signal ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
        return signal + noise

    def add_noise_to_power_system_data(self, df: pd.DataFrame):
        """
        输入原始DataFrame, 输出加噪后的节点/边特征字典。

        返回: {
          'X_nodes': ndarray [num_samples, 472],  # 118*(vang, vmag, pi, qi)
          'X_edges': ndarray [num_samples, 744],  # 186*(pf, pt, qf, qt)
        }
        """
        # 节点特征分段
        
        voltage_angle = df.iloc[:, 1122:1422].values
        voltage_magnitude = df.iloc[:, 2544 :2844].values
        active_power_inj = df.iloc[:, 822:1122].values
        reactive_power_inj = df.iloc[:, 2244:2544].values

        # 边特征分段
        active_from = df.iloc[:, 0:411].values
        active_to = df.iloc[:, 411:822].values
        reactive_from = df.iloc[:, 1422:1833].values
        reactive_to = df.iloc[:, 1833:2244].values

        # 加噪或直通
        vang = self._add_gaussian_noise(voltage_angle, self.voltage_snr)
        vmag = self._add_gaussian_noise(voltage_magnitude, self.voltage_snr)
        pi = self._add_gaussian_noise(active_power_inj, self.power_snr)
        qi = self._add_gaussian_noise(reactive_power_inj, self.power_snr)

        pf = self._add_gaussian_noise(active_from, self.power_snr)
        pt = self._add_gaussian_noise(active_to, self.power_snr)
        qf = self._add_gaussian_noise(reactive_from, self.power_snr)
        qt = self._add_gaussian_noise(reactive_to, self.power_snr)

        X_nodes = np.concatenate((pi, vang, qi, vmag), axis=1)
        X_edges = np.concatenate((pf, pt, qf, qt), axis=1)

        return {'X_nodes': X_nodes, 'X_edges': X_edges}


