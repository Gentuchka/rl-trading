import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedCustomNetwork(nn.Module):
    def __init__(self, 
                 window_shape,  # (agent_history_len, data_channels)
                 extras_size=4, 
                 hist_onehot_size=None,
                 num_actions=3,
                 lstm_hidden_size=128,
                 lstm_num_layers=1,
                 fc_sizes=[256, 128],
                 dropout_rate=0.2):
        super(EnhancedCustomNetwork, self).__init__()
        
        self.window_shape = window_shape
        self.agent_history_len = window_shape[0]
        self.data_channels = window_shape[1]
        self.extras_size = extras_size
        self.hist_onehot_size = hist_onehot_size
        self.num_actions = num_actions
        self.dropout_rate = dropout_rate
        
        # LSTM для обработки window (временных рядов)
        self.lstm = nn.LSTM(
            input_size=self.data_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0
        )
        
        # BatchNorm для LSTM output
        self.lstm_bn = nn.BatchNorm1d(lstm_hidden_size)
        
        # Enhanced linear layers для extras с BatchNorm и Dropout
        self.extras_fc = nn.Sequential(
            nn.Linear(extras_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Enhanced linear layers для hist_onehot (если используется)
        if hist_onehot_size is not None and hist_onehot_size > 0:
            self.hist_fc = nn.Sequential(
                nn.Linear(hist_onehot_size, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                
                nn.Linear(64, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            )
            combined_size = lstm_hidden_size + 32 + 32
        else:
            self.hist_fc = None
            combined_size = lstm_hidden_size + 32
        
        # Enhanced final layers с BatchNorm и Dropout
        self.final_layers = nn.Sequential()
        input_size = combined_size
        
        for i, fc_size in enumerate(fc_sizes):
            self.final_layers.add_module(f'fc_{i}', nn.Linear(input_size, fc_size))
            self.final_layers.add_module(f'bn_{i}', nn.BatchNorm1d(fc_size))
            self.final_layers.add_module(f'relu_{i}', nn.ReLU())
            self.final_layers.add_module(f'dropout_{i}', nn.Dropout(dropout_rate))
            input_size = fc_size
        
        # Output layer (без BatchNorm и активации)
        self.output_layer = nn.Linear(input_size, num_actions)
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Инициализация весов для лучшей сходимости"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
                        # Установка forget gate bias в 1 для LSTM
                        if len(param) > 1:
                            param.data[module.hidden_size:module.hidden_size*2].fill_(1)
        
    def forward(self, x):
        # Разделяем вход на компоненты
        batch_size = x.shape[0]
        
        # Вычисляем размеры каждой части
        window_size = self.agent_history_len * self.data_channels
        extras_size = self.extras_size
        hist_size = self.hist_onehot_size if self.hist_onehot_size else 0
        
        # Разделяем тензор
        window = x[:, :window_size]
        extras = x[:, window_size:window_size + extras_size]
        
        if hist_size > 0:
            hist_onehot = x[:, window_size + extras_size:window_size + extras_size + hist_size]
        else:
            hist_onehot = None
        
        # Обработка window через LSTM
        window_reshaped = window.view(batch_size, self.agent_history_len, self.data_channels)
        lstm_out, (hidden, cell) = self.lstm(window_reshaped)
        
        # Берем последний hidden state и применяем BatchNorm
        window_processed = hidden[-1]  # [batch_size, lstm_hidden_size]
        window_processed = self.lstm_bn(window_processed)
        
        # Обработка extras
        extras_processed = self.extras_fc(extras)
        
        # Обработка hist_onehot (если есть)
        if hist_onehot is not None and self.hist_fc is not None:
            hist_processed = self.hist_fc(hist_onehot)
            # Конкатенируем все обработанные компоненты
            combined = torch.cat([window_processed, extras_processed, hist_processed], dim=1)
        else:
            combined = torch.cat([window_processed, extras_processed], dim=1)
        
        # Final layers
        combined = self.final_layers(combined)
        
        # Output
        action_logits = self.output_layer(combined)
        
        return action_logits

# Альтернативная версия с residual connections (для глубоких сетей)
class ResidualCustomNetwork(nn.Module):
    def __init__(self, 
                 window_shape,
                 extras_size=4, 
                 hist_onehot_size=None,
                 num_actions=3,
                 lstm_hidden_size=128,
                 lstm_num_layers=1,
                 fc_sizes=[256, 128],
                 dropout_rate=0.2):
        super(ResidualCustomNetwork, self).__init__()
        
        self.window_shape = window_shape
        self.agent_history_len = window_shape[0]
        self.data_channels = window_shape[1]
        self.extras_size = extras_size
        self.hist_onehot_size = hist_onehot_size
        self.num_actions = num_actions
        
        # LSTM часть (без изменений)
        self.lstm = nn.LSTM(
            input_size=self.data_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0
        )
        self.lstm_bn = nn.BatchNorm1d(lstm_hidden_size)
        
        # Extras processing
        self.extras_fc = self._make_fc_block(extras_size, [64, 32], dropout_rate)
        
        # History processing
        if hist_onehot_size is not None and hist_onehot_size > 0:
            self.hist_fc = self._make_fc_block(hist_onehot_size, [64, 32], dropout_rate)
            combined_size = lstm_hidden_size + 32 + 32
        else:
            self.hist_fc = None
            combined_size = lstm_hidden_size + 32
        
        # Residual final layers
        self.final_layers = self._make_residual_blocks(combined_size, fc_sizes, dropout_rate)
        
        # Output
        self.output_layer = nn.Linear(fc_sizes[-1], num_actions)
        
        self._initialize_weights()
    
    def _make_fc_block(self, input_size, layer_sizes, dropout_rate):
        layers = []
        current_size = input_size
        
        for size in layer_sizes:
            layers.extend([
                nn.Linear(current_size, size),
                nn.BatchNorm1d(size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            current_size = size
        
        return nn.Sequential(*layers)
    
    def _make_residual_blocks(self, input_size, layer_sizes, dropout_rate):
        layers = []
        current_size = input_size
        
        for i, size in enumerate(layer_sizes):
            # Residual block
            block = nn.Sequential(
                nn.Linear(current_size, size),
                nn.BatchNorm1d(size),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(size, size),
                nn.BatchNorm1d(size),
            )
            
            # Skip connection если размеры совпадают
            if current_size == size:
                skip_connection = nn.Identity()
            else:
                skip_connection = nn.Sequential(
                    nn.Linear(current_size, size),
                    nn.BatchNorm1d(size)
                )
            
            layers.append(nn.ModuleList([block, skip_connection]))
            current_size = size
        
        return nn.ModuleList(layers)
    
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Вычисляем размеры
        window_size = self.agent_history_len * self.data_channels
        extras_size = self.extras_size
        hist_size = self.hist_onehot_size if self.hist_onehot_size else 0
        
        # Разделение
        window = x[:, :window_size]
        extras = x[:, window_size:window_size + extras_size]
        hist_onehot = x[:, window_size + extras_size:window_size + extras_size + hist_size] if hist_size > 0 else None
        
        # Обработка window
        window_reshaped = window.view(batch_size, self.agent_history_len, self.data_channels)
        lstm_out, (hidden, cell) = self.lstm(window_reshaped)
        window_processed = self.lstm_bn(hidden[-1])
        
        # Обработка extras и history
        extras_processed = self.extras_fc(extras)
        if hist_onehot is not None and self.hist_fc is not None:
            hist_processed = self.hist_fc(hist_onehot)
            combined = torch.cat([window_processed, extras_processed, hist_processed], dim=1)
        else:
            combined = torch.cat([window_processed, extras_processed], dim=1)
        
        # Residual final layers
        for block, skip in self.final_layers:
            residual = combined
            combined = block(combined)
            combined = F.relu(combined + skip(residual))
        
        # Output
        action_logits = self.output_layer(combined)
        
        return action_logits

# Фабричная функция для создания сети
def create_enhanced_network(env, use_residual=False, **kwargs):
    """
    Создает улучшенную сеть на основе параметров environment
    """
    window_shape = (env.agent_history_len, len(env.data_channels))
    hist_onehot_size = env.history_vector_size
    
    network_class = ResidualCustomNetwork if use_residual else EnhancedCustomNetwork
    
    return network_class(
        window_shape=window_shape,
        extras_size=4,  # position, unrealized, time_elapsed, time_remaining
        hist_onehot_size=hist_onehot_size,
        num_actions=env.num_actions,
        **kwargs
    )

# Пример использования
def example_usage():
    # Создаем mock environment для примера
    class MockEnv:
        def __init__(self):
            self.agent_history_len = 50
            self.data_channels = ["open", "high", "low", "close", "volume"]
            self.history_vector_size = 20  # например, 5 действий * 4 шага истории
            self.num_actions = 3
    
    env = MockEnv()
    
    # Базовая улучшенная сеть
    net = create_enhanced_network(
        env, 
        lstm_hidden_size=128,
        fc_sizes=[256, 128],
        dropout_rate=0.2
    )
    
    # Или residual сеть
    residual_net = create_enhanced_network(
        env,
        use_residual=True,
        lstm_hidden_size=128,
        fc_sizes=[256, 128],
        dropout_rate=0.2
    )
    
    print("Базовая улучшенная сеть:")
    print(net)
    
    print("\nResidual сеть:")
    print(residual_net)

if __name__ == "__main__":
    example_usage()