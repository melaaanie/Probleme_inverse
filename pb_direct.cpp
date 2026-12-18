// ============================================================
//  pb_direct.cpp — Projet 3 : Poutre de pont, problème direct
//  Élasticité plane (contraintes planes), éléments finis Q1
//  K(alpha) U_k = F_k ,  K(alpha) = sum_e alpha_e K_e^0 ,  k = 1,2,3
// ============================================================

#include <iostream>     // affichage console
#include <fstream>      // écriture des résultats dans un fichier
#include <string>       // noms de fichiers
#include <vector>       // tableaux dynamiques (alpha, ddl bloqués...)
#include <array>        // tableaux de taille fixe (8 ddl par élément)
#include <cstdlib>      // std::exit
#include <cmath>       // sqrt, fabs...
#include <Eigen/Dense>  // matrices denses : D0, KE0, U
#include <Eigen/Sparse> // matrice de rigidité globale creuse
#include <Eigen/SparseCholesky> // solveur SimplicialLDLT (K symétrique déf. positive)

using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::Matrix3d;
using SpMat   = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;

// ------------------------------------------------------------
// Données de l'énoncé (transparent 22)
// ------------------------------------------------------------
namespace data {
    const double l   = 12.0;     // longueur de la poutre [m]
    const double h   = 2.0;      // hauteur [m]
    const double t   = 0.3;      // épaisseur [m]
    const double E0  = 30e9;     // module d'Young du matériau sain [Pa]
    const double nu  = 0.2;      // coefficient de Poisson
    const double P   = 500e3;    // charge d'essai totale [N]
    const double a   = 0.8;      // largeur d'application de la charge [m]
    const double xc[3] = {3.0, 6.0, 9.0}; // centres des 3 chargements [m]
    const int nx = 120, ny = 20; // maillage 
    const int ncas = 3;          // nombre de chargements
}

// ------------------------------------------------------------
// Maillage régulier en Q1
// Nœud (i,j), i = 0..nx, j = 0..ny  ->  n = j*(nx+1) + i
// ddl : 2n (u1, horizontal) et 2n+1 (u2, vertical)
// Avec 120 x 20 : 121*21 = 2541 nœuds, 5082 ddl, 2400 éléments.
// ------------------------------------------------------------
struct Mesh {
    int nx, ny;                 // nombre d'éléments en x et en y
    double dx, dy;              // taille d'un élément
    int nnodes;                 // (nx+1)(ny+1)
    int ndof;                   // 2 * nnodes
    int nel;                    // nx * ny
    MatrixXd coords;            // coordonnées des nœuds (nnodes × 2)
    std::vector<std::array<int, 8>> edof; // 8 ddl de chaque élément (ordre anti-horaire)
};

// ------------------------------------------------------------
// build_mesh : maillage régulier nx × ny de (0,l)×(0,h).
// Remplit coords, et edof[e] = ddl des 4 nœuds de l'élément e
// (bas-gauche, bas-droite, haut-droite, haut-gauche), même ordre
// que celui utilisé pour KE0. Élément e = j*nx + i.
// ------------------------------------------------------------
Mesh build_mesh(int nx, int ny, double l, double h);

// ------------------------------------------------------------
// hooke : matrice C0 (3×3) en contraintes planes, notation de Voigt
// (eps_xx, eps_yy, 2 eps_xy) :
//   E0/(1-nu²) * [[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]]
// ------------------------------------------------------------
Matrix3d hooke(double E0, double nu);

// ------------------------------------------------------------
// element_stiffness : matrice de rigidité élémentaire K_e^0 (8×8)
// du matériau sain (alpha = 1) pour un Q1 de taille dx × dy :
//   K_e^0 = t * ∫ B^T C0 B dx   (Gauss 2×2).
// Identique pour tous les éléments (maillage régulier) -> calculée une fois.
// ------------------------------------------------------------
MatrixXd element_stiffness(double dx, double dy, const Matrix3d& D0, double t);

// ------------------------------------------------------------
// assemble : K(alpha) = sum_e alpha_e K_e^0 (ndof × ndof, creuse).
// Boucle sur les éléments, ajoute alpha[e]*KE0(a,b) en
// (edof[e][a], edof[e][b]) via des triplets, puis setFromTriplets.
// alpha : 2400 valeurs (une par élément). Pour la paramétrisation
// à 12 tranches, on construit d'abord alpha par élément (cf. expand_alpha).
// ------------------------------------------------------------
SpMat assemble(const std::vector<double>& alpha, const MatrixXd& KE0,
               const Mesh& mesh);

// ------------------------------------------------------------
// load_vector : vecteur F_k (ndof) pour le chargement k = 0,1,2.
// Charge verticale vers le bas, totale P = 500 kN, répartie sur
// [xc[k]-0.4, xc[k]+0.4] de la face supérieure Γ_N (y = h) avec un
// profil triangulaire (max au centre, nul aux bords) :
//   g(x) = (2P/a) * (1 - |x - xc|/(a/2)) / t   [pression sur l'épaisseur]
// Intégration sur chaque arête supérieure avec les fonctions de forme
// linéaires -> contribution aux ddl u2 des nœuds du haut.
// Vérifier : somme des composantes = -P.
// ------------------------------------------------------------
VectorXd load_vector(int k, const Mesh& mesh);

// ------------------------------------------------------------
// fixed_dofs : ddl bloqués
//  - u2 = 0 sur tous les nœuds des sections x = 0 (Γ_0) et x = l (Γ_l)
//  - u1 = 0 en un seul nœud (ex. nœud (0, h/2) ou (0,0)) pour fixer
//    la translation horizontale sans créer d'effort.
// ------------------------------------------------------------
std::vector<int> fixed_dofs(const Mesh& mesh);

// ------------------------------------------------------------
// solve : pour alpha (par élément) donné, assemble K(alpha), impose les
// ddl bloqués (élimination : on résout sur les ddl libres, ou on met
// 1 sur la diagonale et 0 sur ligne/colonne + F = 0), factorise UNE
// fois avec SimplicialLDLT, et résout pour les 3 chargements.
// Renvoie U (ndof × 3) = (5082 × 3).
// ------------------------------------------------------------
MatrixXd solve(const std::vector<double>& alpha, const Mesh& mesh,
               const MatrixXd& KE0);

// ============================================================
int main() {
    mesh = build_mesh(data::nx, data::ny, data::l, data::h)
    C0   = hooke(data::E0, data::nu)
    KE0  = element_stiffness(mesh.dx, mesh.dy, C0, data::t)
    U = solve(alpha, mesh, KE0)
    return 0;
}

// ============================================================
//  Implémentations
// ============================================================

Mesh build_mesh(int nx, int ny, double l, double h)
{
    Mesh m;
    m.nx = nx;
    m.ny = ny;
    m.dx = l / nx;
    m.dy = h / ny;
    m.nnodes = (nx + 1) * (ny + 1);
    m.ndof   = 2 * m.nnodes;
    m.nel    = nx * ny;

    // Coordonnées des nœuds 
    m.coords.resize(m.nnodes, 2);
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            int n = j * (nx + 1) + i;
            m.coords(n, 0) = i * m.dx;
            m.coords(n, 1) = j * m.dy;
        }
    }

    // Connectivité : élément e = j*nx + i
    m.edof.resize(m.nel);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int e  = j * nx + i;
            int n1 = j * (nx + 1) + i;   // bas-gauche
            int n2 = n1 + 1;             // bas-droite
            int n4 = n1 + (nx + 1);      // haut-gauche
            int n3 = n4 + 1;             // haut-droite
            int nodes[4] = {n1, n2, n3, n4};
            for (int a = 0; a < 4; ++a) {
                m.edof[e][2 * a]     = 2 * nodes[a];     // u1
                m.edof[e][2 * a + 1] = 2 * nodes[a] + 1; // u2
            }
        }
    }
    return m;
}

// Loi de Hooke isotrope en contraintes planes (sigma_zz = 0),
// notation de Voigt : sigma = (s_xx, s_yy, s_xy), eps = (e_xx, e_yy, 2 e_xy)
Matrix3d hooke(double E0, double nu)
{
    Matrix3d D;
    D << 1.0, nu,  0.0,
         nu,  1.0, 0.0,
         0.0, 0.0, (1.0 - nu) / 2.0;
    return E0 / (1.0 - nu * nu) * D;
}

// Rigidité élémentaire Q1 (rectangle dx × dy), matériau sain :
//   KE0 = t * ∫_e B^T D0 B dx dy, intégration de Gauss 2×2.
// Nœuds locaux (anti-horaire) : (xi,eta) = (-1,-1), (1,-1), (1,1), (-1,1)
// ddl locaux : [u1_1, u2_1, u1_2, u2_2, u1_3, u2_3, u1_4, u2_4]
MatrixXd element_stiffness(double dx, double dy, const Matrix3d& D0, double t)
{
    const double xi_n[4]  = {-1.0,  1.0, 1.0, -1.0};
    const double eta_n[4] = {-1.0, -1.0, 1.0,  1.0};

    // Points et poids de Gauss (2 points par direction, poids = 1)
    const double g = 1.0 / std::sqrt(3.0);
    const double gp[2] = {-g, g};

    // Jacobien constant pour un rectangle : x = dx/2 (xi+1), y = dy/2 (eta+1)
    const double detJ = dx * dy / 4.0;

    MatrixXd KE = MatrixXd::Zero(8, 8);

    for (double xi : gp) {
        for (double eta : gp) {
            // Dérivées des fonctions de forme N_a = 1/4 (1+xi xi_a)(1+eta eta_a)
            // par rapport à x et y (chaîne : d/dx = 2/dx d/dxi, d/dy = 2/dy d/deta)
            Eigen::Matrix<double, 3, 8> B = Eigen::Matrix<double, 3, 8>::Zero();
            for (int a = 0; a < 4; ++a) {
                double dN_dxi  = 0.25 * xi_n[a]  * (1.0 + eta * eta_n[a]);
                double dN_deta = 0.25 * eta_n[a] * (1.0 + xi  * xi_n[a]);
                double dN_dx = dN_dxi  * 2.0 / dx;
                double dN_dy = dN_deta * 2.0 / dy;

                B(0, 2 * a)     = dN_dx;   // eps_xx = du1/dx
                B(1, 2 * a + 1) = dN_dy;   // eps_yy = du2/dy
                B(2, 2 * a)     = dN_dy;   // gamma_xy = du1/dy + du2/dx
                B(2, 2 * a + 1) = dN_dx;
            }
            KE += t * B.transpose() * D0 * B * detJ; // poids = 1
        }
    }
    return KE;
}

// Résout K(alpha) U_k = F_k pour les 3 chargements. Renvoie U (ndof × 3).
MatrixXd solve(const std::vector<double>& alpha, const Mesh& mesh,
               const MatrixXd& KE0)
{
    // 1. Assemblage de K(alpha) = sum_e alpha_e K_e^0
    SpMat K = assemble(alpha, KE0, mesh);

    // 2. Second membre : une colonne par chargement
    MatrixXd F(mesh.ndof, data::ncas);
    for (int k = 0; k < data::ncas; ++k)
        F.col(k) = load_vector(k, mesh);

    // 3. Conditions aux limites de Dirichlet homogènes (u = 0)
    //    On annule lignes et colonnes des ddl bloqués, on met 1 sur la
    //    diagonale et 0 dans F : l'équation devient u_i = 0, et K reste
    //    symétrique définie positive.
    for (int i : fixed_dofs(mesh)) {
        // Parcours des termes non nuls de la colonne i : K(j, i).
        // K est symétrique, donc la ligne i a ses termes aux mêmes j.
        for (SpMat::InnerIterator it(K, i); it; ++it) {
            int j = it.row();
            it.valueRef() = 0.0;      // colonne i : K(j, i) = 0
            K.coeffRef(i, j) = 0.0;   // ligne i   : K(i, j) = 0
        }
        K.coeffRef(i, i) = 1.0;       // équation u_i = 0
        F.row(i).setZero();           // pour les 3 chargements
    }

    // 4. Factorisation de Cholesky (LDL^T) une seule fois,
    //    puis 3 résolutions triangulaires (une par chargement)
    Eigen::SimplicialLDLT<SpMat> solver;
    solver.compute(K);
    if (solver.info() != Eigen::Success) {
        std::cerr << "solve : factorisation echouee (K singuliere ?)\n";
        std::exit(EXIT_FAILURE);
    }
    MatrixXd U = solver.solve(F);
    return U;
}

// ddl bloqués : u2 = 0 sur les sections x = 0 et x = l,
//               u1 = 0 en un nœud (milieu de la section x = 0)
std::vector<int> fixed_dofs(const Mesh& mesh)
{
    std::vector<int> dofs;
    const int nx = mesh.nx, ny = mesh.ny;

    for (int j = 0; j <= ny; ++j) {
        int n_left  = j * (nx + 1);        // nœud (i = 0,  j)
        int n_right = j * (nx + 1) + nx;   // nœud (i = nx, j)
        dofs.push_back(2 * n_left  + 1);   // u2 = 0 sur Γ_0
        dofs.push_back(2 * n_right + 1);   // u2 = 0 sur Γ_l
    }

    int n_mid = (ny / 2) * (nx + 1);       // nœud (0, h/2)
    dofs.push_back(2 * n_mid);             // u1 = 0 : bloque la translation horizontale

    return dofs;
}

// K(alpha) = sum_e alpha_e K_e^0, assemblée en matrice creuse
SpMat assemble(const std::vector<double>& alpha, const MatrixXd& KE0,
               const Mesh& mesh)
{
    // Liste de triplets (ligne, colonne, valeur) : 64 par élément
    std::vector<Triplet> trip;
    trip.reserve(64 * mesh.nel);

    for (int e = 0; e < mesh.nel; ++e) {
        const std::array<int, 8>& dof = mesh.edof[e];   // ddl globaux de l'élément
        for (int a = 0; a < 8; ++a)                      // ddl local a -> global dof[a]
            for (int b = 0; b < 8; ++b)
                trip.emplace_back(dof[a], dof[b], alpha[e] * KE0(a, b));
    }

    // Construction : les triplets à la même position (i, j) sont ADDITIONNÉS
    SpMat K(mesh.ndof, mesh.ndof);
    K.setFromTriplets(trip.begin(), trip.end());
    return K;
}
