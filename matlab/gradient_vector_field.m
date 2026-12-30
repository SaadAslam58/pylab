%% Gradient Vector Field and Contour Map (Example 6)
% f(x, y) = x^2*y - y^3
% Plot the gradient vector field together with a contour map of f.

clc; clear; close all;

%% 1) The function
f = @(x, y) x.^2.*y - y.^3;

%% 2) First partial derivatives (the gradient)
%    df/dx = 2xy        df/dy = x^2 - 3y^2
%    grad f(x, y) = 2xy i + (x^2 - 3y^2) j
fx = @(x, y) 2.*x.*y;
fy = @(x, y) x.^2 - 3.*y.^2;

fprintf('f(x, y) = x^2*y - y^3\n');
fprintf('df/dx = 2xy\n');
fprintf('df/dy = x^2 - 3y^2\n');
fprintf('grad f(x, y) = 2xy i + (x^2 - 3y^2) j\n\n');

% Example: the gradient at the point (1, 2)
fprintf('grad f(1, 2) = %d i + (%d) j\n', fx(1, 2), fy(1, 2));

%% 3) Grids: a fine one for the contours, a coarse one for the arrows
[Xc, Yc] = meshgrid(linspace(-4, 4, 200));
[Xq, Yq] = meshgrid(-4:0.5:4);

U = fx(Xq, Yq);     % i-component of the gradient
V = fy(Xq, Yq);     % j-component of the gradient

%% 4) Plot the contour map and the gradient vectors together
fig = figure;
try theme(fig, 'light'); catch, end   % keeps the plot readable in dark mode (newer MATLAB)
contour(Xc, Yc, f(Xc, Yc), -60:6:60, 'LineWidth', 1.2);   % level curves f(x, y) = k
colormap(spring);
hold on;
quiver(Xq, Yq, U, V, 1.5, 'Color', [0 0.45 0.74], 'LineWidth', 1);   % gradient arrows
plot([-4 4], [0 0], 'k', [0 0], [-4 4], 'k');                        % x and y axes
hold off;
axis equal;
axis([-4 4 -4 4]);
xlabel('x'); ylabel('y');
title('Gradient vector field of f(x, y) = x^2y - y^3 with contour map');
legend('Contours of f', 'Gradient \nabla f', 'Location', 'southoutside', 'Orientation', 'horizontal');

%% 5) How are they related?
fprintf('\nThe gradient vectors are perpendicular to the level curves,\n');
fprintf('they point in the direction in which f increases fastest,\n');
fprintf('and they are longer where the level curves are closer together.\n');
