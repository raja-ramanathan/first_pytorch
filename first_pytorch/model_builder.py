from torch import nn

class TinyVGG(nn.Module):

	def __init__(self, input_shape, hidden_units, output_shape):
		"""
		Constructor that defines the layers for this model
		"""
		super().__init__()
		# layer_1: learn small features
		# (input_shape,64,64) ==> (hidden_units,30,30)
		# OUT = (IN + 2*P - K)/S + 1
		# IN = input size, P = padding, K = Kernel_Size, S = stride 
		self.layer_1 = nn.Sequential(
			nn.Conv2d(in_channels=input_shape,
				out_channels=hidden_units,
				kernel_size=3,
				stride=1,
				padding=0),
			nn.ReLU(),
			nn.Conv2d(in_channels=hidden_units,
				out_channels=hidden_units,
				kernel_size=3,
				stride=1,
				padding=0),
			nn.ReLU(),
			nn.MaxPool2d(kernel_size=2)
		)
		# layer 2: learn large features
		# (input_shape,32,32) ==> (hidden_units,13,13)
		self.layer_2 = nn.Sequential(
			nn.Conv2d(in_channels=hidden_units,
				out_channels=hidden_units,
				kernel_size=3,
				stride=1,
				padding=0),
			nn.ReLU(),
			nn.Conv2d(in_channels=hidden_units,
				out_channels=hidden_units,
				kernel_size=3,
				stride=1,
				padding=0),
			nn.ReLU(),
			nn.MaxPool2d(kernel_size=2)
		)
		# layer 3: classification
		# (hidden_units,13,13) ==> (1,output_shape)
		self.classifier = nn.Sequential(
				nn.Flatten(),
				nn.Linear(in_features=hidden_units*13*13,
				out_features=output_shape)
				)

	def forward(self,x):
		"""
		Predict for the given data
		"""
		x = self.layer_1(x)
		x = self.layer_2(x)
		return self.classifier(x)


