function check_ofdm
% Independent base-MATLAB checks of the OFDM transceiver results (no toolboxes).
rng(5); N = 64; cp = 16; act = [1:26, 38:63]; L = N + cp;
% 1. Gray QAM round trip and unit power
for m = [2 4 6]
    b = randi([0 1], 6000*m, 1); s = qam_map(b, m);
    assert(isequal(qam_demap(s, m), b)); assert(abs(mean(abs(s).^2) - 1) < 0.02);
end
% 2. AWGN BER of a CP-OFDM link with known channel vs closed form
for mb = [2 4 6; 6 10 14]
    m = mb(1); eb = mb(2); nsym = 600;
    b = randi([0 1], nsym*numel(act)*m, 1); X = zeros(N, nsym);
    X(act+1, :) = reshape(qam_map(b, m), numel(act), nsym);
    x = ifft(X)*sqrt(N); x = [x(end-cp+1:end, :); x];
    snr = 10^(eb/10)*m*numel(act)/N;                     % per-sample SNR on the useful part
    n0 = mean(abs(x(:)).^2)/snr;
    y = x + sqrt(n0/2)*(randn(size(x)) + 1j*randn(size(x)));
    Y = fft(y(cp+1:end, :))/sqrt(N); bh = qam_demap(reshape(Y(act+1, :), [], 1), m);
    ber = mean(bh ~= b); th = ber_mqam(eb, m);
    fprintf('AWGN %2d-QAM at %2d dB: BER %.2e, theory %.2e\n', 2^m, eb, ber, th);
    assert(ber > th/1.3 && ber < th*1.3);
end
% 3. Schmidl-Cox: two-half preamble gives timing plateau and fractional CFO
Xp = zeros(N,1); ev = act(mod(act,2) == 0); Xp(ev+1) = sqrt(2)*exp(1j*pi/2*randi([0 3], numel(ev), 1));
p = ifft(Xp)*sqrt(N); p = [p(end-cp+1:end); p];
d0 = 37; eps = 0.31; r = [zeros(d0,1); p; zeros(2*L,1)];
r = r.*exp(2j*pi*eps*(0:numel(r)-1).'/N); r = r + sqrt(0.01/2)*(randn(size(r)) + 1j*randn(size(r)));
h = N/2; M = zeros(numel(r)-N, 1); P = M; Rv = M;
for d = 1:numel(M)
    P(d) = sum(conj(r(d:d+h-1)).*r(d+h:d+2*h-1)); Rv(d) = sum(abs(r(d+h:d+2*h-1)).^2); M(d) = abs(P(d))^2/Rv(d)^2;
end
M(Rv < 0.2*max(Rv)) = 0;                 % noise-only windows: the ratio is unstable there
pl = find(M > 0.9*max(M)); mid = round((pl(1) + pl(end))/2);
eps_hat = angle(P(mid))/pi;
fprintf('Schmidl-Cox: plateau %d..%d (useful part starts at %d), eps %.3f (true 0.31)\n', pl(1)-1, pl(end)-1, d0+cp, eps_hat);
assert(abs(eps_hat - eps) < 0.02 && pl(1)-1 <= d0+cp && pl(end)-1 >= d0+cp - cp/2);
% 4. Rayleigh multipath: CP turns it into flat fading per subcarrier; QPSK BER vs closed form
eb = 15; nd = 600; errs = 0; tot = 0;
for k = 1:nd
    pdp = 10.^(-0.3*(0:3)); pdp = pdp/sum(pdp); hh = sqrt(pdp/2).*(randn(1,4) + 1j*randn(1,4));
    nsym = 6; b = randi([0 1], nsym*numel(act)*2, 1); X = zeros(N, nsym);
    X(act+1, :) = reshape(qam_map(b, 2), numel(act), nsym);
    x = ifft(X)*sqrt(N); x = [x(end-cp+1:end, :); x]; xs = x(:);
    ys = filter(hh, 1, xs); n0 = mean(abs(xs).^2)/(10^(eb/10)*2*numel(act)/N);
    ys = ys + sqrt(n0/2)*(randn(size(ys)) + 1j*randn(size(ys)));
    yy = reshape(ys, L, nsym); Y = fft(yy(cp+1:end, :))/sqrt(N);
    H = fft(hh(:), N); Xh = Y(act+1, :)./H(act+1);
    bh = qam_demap(Xh(:), 2); errs = errs + sum(bh ~= b); tot = tot + numel(b);
end
g = 10^(eb/10); th = 0.5*(1 - sqrt(g/(1+g)));
fprintf('Rayleigh QPSK at %d dB: BER %.2e, theory %.2e\n', eb, errs/tot, th);
assert(errs/tot > th/1.5 && errs/tot < th*1.5);
disp('all OFDM checks passed');
end

function s = qam_map(b, m)
k = m/2; Lv = 2^k; b = reshape(b, m, []).'; w = 2.^(k-1:-1:0).';
ii = b(:,1:k)*w; qq = b(:,k+1:end)*w;
g = bitxor(0:Lv-1, bitshift(0:Lv-1, -1)); [~, inv] = sort(g); lev = 2*(inv-1) - (Lv-1);
s = (lev(ii+1) + 1j*lev(qq+1)).'/sqrt(2*(Lv^2-1)/3);
end

function b = qam_demap(s, m)
k = m/2; Lv = 2^k; sc = sqrt(2*(Lv^2-1)/3);
ax = @(v) dec2bits(bitxor(clamp(round((v*sc + (Lv-1))/2), Lv), bitshift(clamp(round((v*sc + (Lv-1))/2), Lv), -1)), k);
b = reshape([ax(real(s)) ax(imag(s))].', [], 1);
end

function v = clamp(v, Lv), v = min(max(v, 0), Lv-1); end

function B = dec2bits(v, k)
B = zeros(numel(v), k);
for j = 1:k, B(:,j) = bitand(bitshift(v(:), -(k-j)), 1); end
end

function p = ber_mqam(eb, m)
M = 2^m; g = 10^(eb/10);
p = 4/m*(1 - 1/sqrt(M))*0.5*erfc(sqrt(3*m*g/(M-1))/sqrt(2));
end
