clear; clc; close all;

% parameters
Lx = 1;
N = 257;
h = Lx/(N-1);
x = linspace(0, Lx, N)';
epsilon = 0.01;
M = 1;
dt = 0.001;
T = 10;
nsteps = round(T/dt);

scheme = 'nonlinear';
tolNewton = 1e-10; % Newton tolerance on max-norm of the update
maxNewton = 50; % max Newton iterations per time step

snapSteps = round([0, 0.005, 0.01, 0.05, 0.2, 10]/dt); % snapshot times

% discrete Laplacian and fourth derivative
e = ones(N, 1);
D2 = spdiags([e, -2*e, e], -1:1, N, N);
D2(1, 2) = 2; % boundary conditions
D2(N, N-1) = 2;
D2 = D2 / h^2;
D4 = D2 * D2;
I = speye(N);

% initial condition
rng(1);
phi = 0.01 * (2*rand(N,1) - 1);

% diagnostics
mass = @(p) trapz(x, p);
energy = @(p) trapz(x, 0.25*(p.^2 - 1).^2) + 0.5*epsilon^2 * sum(diff(p).^2) / h;

t_hist = (0:nsteps) * dt;
E_hist = zeros(1, nsteps+1);
m_hist = zeros(1, nsteps+1);
E_hist(1) = energy(phi);
m_hist(1) = mass(phi);

snaps = cell(numel(snapSteps), 1);
snapTimes = snapSteps * dt;
k = find(snapSteps == 0, 1);
if ~isempty(k), snaps{k} = phi; end

% time stepping
newtonIts = zeros(1, nsteps);
tic;
for n = 1:nsteps
    switch scheme
        case 'linear'
            q = phi.^2;
            A = I - dt*M*(D2 * spdiags(q,0,N,N)) + dt*M*epsilon^2 * D4;
            rhs = phi - dt*M*(D2 * phi);
            phi = A \ rhs;

        case 'nonlinear'
            phiOld = phi;
            u = phiOld;
            converged = false;
            for it = 1:maxNewton
                F = u - phiOld - dt*M*(D2 * (u.^3 - phiOld - epsilon^2*(D2*u)));
                J = I - dt*M*(D2 * spdiags(3*u.^2,0,N,N)) + dt*M*epsilon^2 * D4;
                du = -(J \ F);
                u = u + du;
                if norm(du, inf) < tolNewton
                    converged = true;
                    break;
                end
            end
            if ~converged
                warning('Newton did not converge at step %d (dt = %g)', n, dt);
            end
            newtonIts(n) = it;
            phi = u;

        otherwise
            error('Unknown scheme: %s', scheme);
    end

    E_hist(n+1) = energy(phi);
    m_hist(n+1) = mass(phi);

    k = find(snapSteps == n, 1);
    if ~isempty(k), snaps{k} = phi; end
end
fprintf('Scheme: %s | Done: %d steps in %.1f s\n', scheme, nsteps, toc);
if strcmp(scheme, 'nonlinear')
    fprintf('Newton iterations per step: mean %.2f, max %d\n', mean(newtonIts), max(newtonIts));
end
fprintf('Max mass drift: %.3e\n', max(abs(m_hist - m_hist(1))));
fprintf('Max energy increase between steps: %.3e (should be <= ~0)\n', max(diff(E_hist)));

% plots

% solution
figure('Name', 'Snapshots', 'NumberTitle', 'off'); hold on;
cols = lines(numel(snapSteps));
for k = 1:numel(snapSteps)
    if ~isempty(snaps{k})
        plot(x, snaps{k}, 'Color', cols(k,:), 'LineWidth', 1.2, 'DisplayName', sprintf('t = %.3g', snapTimes(k)));
    end
end
xlabel('x'); ylabel('\phi'); title(['Solution to the 1D Cahn-Hilliard equation (' scheme ')']);
legend('Location', 'best'); grid on; ylim([-1.2 1.2]);

% free energy
figure('Name', 'Free energy', 'NumberTitle', 'off');
semilogx(t_hist(2:end), E_hist(2:end), 'LineWidth', 1.2);
xlabel('t'); ylabel('E(\phi)'); title(['Free energy (' scheme ')']); grid on;

% mass drift
figure('Name', 'Mass drift', 'NumberTitle', 'off');
semilogx(t_hist(2:end), m_hist(2:end) - m_hist(1), 'LineWidth', 1.2);
xlabel('t'); ylabel('\int\phi dx - \int\phi_0 dx'); title(['Mass drift (' scheme ')']); grid on;
