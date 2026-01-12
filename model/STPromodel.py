import torch
import torch.nn as nn
from model.AGCRNCell import AGCRNCell
from model.DualInfoTransformer import DualInfoTransformer
import torch.nn.functional as F
from sklearn.cluster import KMeans,SpectralClustering,AgglomerativeClustering
from einops import rearrange
class Dual(nn.Module):
    def __init__(self):
        super(Dual, self).__init__()

        self.W = nn.Parameter(torch.randn(207, 128), requires_grad=True)
        
        self.Wdo = nn.Parameter(torch.randn(207,128), requires_grad=True)
        self.interact=DualInfoTransformer()
    def forward(self, x,x_do):
       
        
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
        
        x=rearrange(x,'b t n d-> b n (t d)',t=3,d=69,n=23)
        x_do=rearrange(x_do,'b t n d-> b n (t d)',t=3,d=69,n=23)
        
        x=F.relu(torch.matmul(x, self.W))
        x_do=F.relu(torch.matmul(x_do, self.W))
        
        intract,_=self.interact(x,x_do)
          
        inner_states = []
        for i in range(3):
            inner_states.append(intract)
               
            # print("===")
            # print(inner_states.shape)
            
        intract = torch.stack(inner_states, dim=1)
     
        return intract
      
    


class MultiLayerPerceptron(nn.Module):
    """Multi-Layer Perceptron with residual links."""

    def __init__(self, input_dim, hidden_dim) -> None:
        super().__init__()
        self.fc1 = nn.Linear(
            input_dim,  hidden_dim)
        
        self.act = nn.ReLU()
        self.drop = nn.Dropout(p=0.2)

    def forward(self, input_data: torch.Tensor) -> torch.Tensor:
        """Feed forward of MLP.

        Args:
            input_data (torch.Tensor): input data with shape [B, D, N]

        Returns:
            torch.Tensor: latent repr
        """
        
        
        hidden = self.drop(self.act(self.fc1(input_data)))  # MLP
        # hidden = hidden + input_data                           # residual
        return hidden    
    
# class hyperinfor(nn.Module):
#     def __init__(self, node_num, dim_in, dim_out):
#         super(hyperinfor, self).__init__()
#         self.node_num=node_num
#         self.input_dim = dim_in
#         self.MLP= MultiLayerPerceptron(dim_in,dim_out)
#         # self.W = nn.Parameter(torch.randn(69*dim_out, 23), requires_grad=True)
#         # self.U = nn.Parameter(torch.randn(16,16), requires_grad=True)
#         # self.Wdo = nn.Parameter(torch.randn(69*dim_out,23), requires_grad=True)
#         # self.Udo = nn.Parameter(torch.randn(16,16), requires_grad=True)
#         # #聚类消融实验参数
#         # self.WC=nn.Parameter(torch.randn(24, 23), requires_grad=True)
#         # self.WCdo=nn.Parameter(torch.randn(24, 23), requires_grad=True)
#     def forward(self, x, x_do):
#         #shape of x: (B, T, N, D)
#         #shape of init_state: (num_layers, B, N, hidden_dim)
       
#         # assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
#         # print(x.shape)
#         seq_length = x.shape[1]
#         out_dim=x.shape[-1]
        
#         # x=rearrange(x,'b l n d-> b d l n')
#         h=self.MLP(x)
#         # h=rearrange(h,'b t n d-> b n t d')
       
#         H=h.reshape(-1,out_dim)
#         hypercluster = KMeans(n_clusters=23, random_state=42).fit(H.cpu().detach().numpy())
#         # hypercluster = SpectralClustering(n_clusters=23, affinity='nearest_neighbors').fit(H.cpu().detach().numpy())
#         # hypercluster=AgglomerativeClustering(n_clusters=23).fit(H.cpu().detach().numpy())
#         hypercluster = torch.tensor(hypercluster.labels_, dtype=torch.long)
        
#         num_classes = 23  # 聚类数量
#         hypercluster = torch.nn.functional.one_hot(hypercluster, num_classes=num_classes).float().to('cuda:0')
       
        
#         # #聚类个数的消融实验
#         # hypercluster=torch.matmul(hypercluster, self.WC)
        
#         hypercluster=rearrange(hypercluster,'(b t d) n-> b t n d',t=3,d=69,n=23)
#         E=F.relu(hypercluster)
#         # E=F.relu(torch.matmul(torch.matmul(self.U, hypercluster.transpose(0, 1)), H))+torch.matmul(hypercluster.transpose(0, 1),H)
#         # Ft=torch.matmul(hypercluster,E)
#         # Ft=Ft.reshape(-1,seq_length,self.node_num,out_dim)
       
        
#         # x_do=rearrange(x_do,'b l n d-> b d l n')
#         h_do=self.MLP(x_do)
#         # h_do=rearrange(h_do,'b t n d-> b d t n')
#         Hdo=h_do.reshape(-1,out_dim)
#         hyperclusterdo = KMeans(n_clusters=23, random_state=42).fit(Hdo.cpu().detach().numpy())
#         # hyperclusterdo=SpectralClustering(n_clusters=23, affinity='nearest_neighbors').fit(Hdo.cpu().detach().numpy())
#         hyperclusterdo=AgglomerativeClustering(n_clusters=23).fit(Hdo.cpu().detach().numpy())
       
#         hyperclusterdo= torch.tensor(hyperclusterdo.labels_, dtype=torch.long)
         
#         num_classes = 23  # 聚类数量
#         hyperclusterdo = torch.nn.functional.one_hot(hyperclusterdo, num_classes=num_classes).float().to('cuda:0')
       
        
        
#         hyperclusterdo=rearrange(hyperclusterdo,'(b t d) n-> b t n d',t=3,d=69,n=23)
#         Edo=F.relu(hyperclusterdo)
#         # Edo=F.relu(torch.matmul(torch.matmul(self.Udo, hyperclusterdo.transpose(0, 1)), Hdo))+torch.matmul(hyperclusterdo.transpose(0, 1),Hdo)
#         # Ftdo=torch.matmul(hyperclusterdo,Edo)
#         # Ftdo=Ftdo.reshape(-1,seq_length,self.node_num,out_dim)
      
        
        
       
#         # Ft=Ft
#         # Ftdo=Ftdo

#         return E,Edo
class hyperinfor(nn.Module):
    def __init__(self, node_num, dim_in, dim_out):
        super(hyperinfor, self).__init__()
        self.node_num=node_num
        self.input_dim = dim_in
        self.MLP= MultiLayerPerceptron(dim_in,dim_out)
        self.W = nn.Parameter(torch.randn(dim_out, 22), requires_grad=True)
        
        self.Wdo = nn.Parameter(torch.randn(dim_out,22), requires_grad=True)
        
        # #聚类消融实验参数
        self.WC=nn.Parameter(torch.randn(22, 23), requires_grad=True)
        self.WCdo=nn.Parameter(torch.randn(22, 23), requires_grad=True)
    def forward(self, x, x_do):
       
        out_dim=x.shape[-1]
       
        h=self.MLP(x)
       
       
        H=h.reshape(-1,out_dim)
        hypercluster=torch.matmul(H, self.W)
        
       
        
        #聚类个数的消融实验
        hypercluster=torch.matmul(hypercluster, self.WC)
        
        hypercluster=rearrange(hypercluster,'(b t d) n-> b t n d',t=3,d=69,n=23)
        E=F.relu(hypercluster)     
        h_do=self.MLP(x_do)
       
        Hdo=h_do.reshape(-1,out_dim)
        hyperclusterdo=torch.matmul(Hdo, self.Wdo)
        # #聚类个数的消融实验
        hyperclusterdo=torch.matmul(hyperclusterdo, self.WCdo)

       
        hyperclusterdo=rearrange(hyperclusterdo,'(b t d) n-> b t n d',t=3,d=69,n=23)
        Edo=F.relu(hyperclusterdo)
      
      
        
        
       
        # Ft=Ft
        # Ftdo=Ftdo

        return E,Edo
    
    
class STProm(nn.Module):
    def __init__(self, args):
        super(STProm, self).__init__()
        self.num_node = args.num_nodes
        self.input_dim = args.input_dim
        self.hidden_dim = args.rnn_units
        self.output_dim = args.output_dim
        self.horizon = args.horizon
        self.num_layers = args.num_layers

        self.default_graph = args.default_graph
        
       
        self.node_embeddings = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True)
        self.node_embeddingsdo = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True)
        self.hyperg = hyperinfor(args.num_nodes, 69,69)
        self.encoder = Dual()
      

        #predictor
        self.end_conv = nn.Conv2d(1, args.horizon * self.output_dim*3, kernel_size=(1, self.hidden_dim), bias=True)
        
    def forward(self, source, source_do,targets,xtime,teacher_forcing_ratio=0.5):
        
        source,source_do=self.hyperg(source,source_do)
       
     
        
        output = self.encoder(source,source_do)     
        output = output[:, -1:, :, :]                                


        #CNN based predictor
        output =self.end_conv((output))          
        output = output.squeeze(-1).reshape(-1, self.horizon, self.output_dim, 3*self.num_node)
        output = output.permute(0, 1, 3, 2)   
        

        return output