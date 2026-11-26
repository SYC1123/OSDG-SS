import torch
import kmeans1d


class CovMatrix_ISW:
    def __init__(self, dim, relax_denom=0, clusters=3, device="cpu"):
        super(CovMatrix_ISW, self).__init__()

        self.dim = dim
        self.i = torch.eye(dim, dim, device=device)

        self.reversal_i = torch.ones(dim, dim, device=device).triu(diagonal=1)

        self.num_off_diagonal = torch.sum(self.reversal_i)
        self.num_sensitive = 0
        self.var_matrix = None
        self.count_var_cov = 0
        self.mask_matrix = None
        self.clusters = clusters
        if relax_denom == 0:  # kmeans1d clustering setting for ISW
            self.margin = 0
        else:  # do not use
            self.margin = self.num_off_diagonal // relax_denom

    def get_eye_matrix(self):
        return self.i, self.reversal_i

    def get_mask_matrix(self, mask=True):
        if self.mask_matrix is None:
            self.set_mask_matrix()
        return self.i, self.mask_matrix, 0, self.num_sensitive.clamp_min(1)

    def reset_mask_matrix(self):
        self.mask_matrix = None

    def set_mask_matrix(self):
        if self.var_matrix is None or self.count_var_cov == 0:
            raise RuntimeError("Collect source covariance before selecting ISW masks")
        self.var_matrix = self.var_matrix / self.count_var_cov
        var_flatten = torch.flatten(self.var_matrix)

        if self.margin == 0:  # kmeans1d clustering setting for ISW
            clusters, centroids = kmeans1d.cluster(
                var_flatten.detach().cpu().tolist(), self.clusters
            )  # 50 clusters
            num_sensitive = var_flatten.size()[0] - clusters.count(
                0
            )  # 1: Insensitive Cov, 2~50: Sensitive Cov
            _, indices = torch.topk(var_flatten, k=int(num_sensitive))
        else:  # do not use
            num_sensitive = self.num_off_diagonal - self.margin
            _, indices = torch.topk(var_flatten, k=int(num_sensitive))
        mask_matrix = torch.zeros(self.dim * self.dim, device=self.i.device)
        mask_matrix[indices] = 1

        if self.mask_matrix is not None:
            self.mask_matrix = (
                self.mask_matrix.int() & mask_matrix.view(self.dim, self.dim).int()
            ).float()
        else:
            self.mask_matrix = mask_matrix.view(self.dim, self.dim)
        self.num_sensitive = torch.sum(self.mask_matrix)

        self.var_matrix = None
        self.count_var_cov = 0

    def set_variance_of_covariance(self, var_cov):
        if self.var_matrix is None:
            self.var_matrix = var_cov
        else:
            self.var_matrix = self.var_matrix + var_cov
        self.count_var_cov += 1
