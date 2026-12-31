#include "Engine.h"

namespace ang
{
namespace
{
constexpr float pi = juce::MathConstants<float>::pi;
float fade (float x)
{
    const float t = std::clamp (x, 0.f, 1.f);
    return t*t*(3-2*t);
}
}

Rule Scale::rule (int note) const
{
    static constexpr int masks[] {
        0xfff, 0xab5, 0x5ad, 0x9ad, 0x295, 0x4a9, 0x6ad, 0x6b5
    };
    const auto index = degree (note);
    if (edits[index] != Rule::inherit) return edits[index];
    return (masks[std::clamp (scale,0,7)] & (1 << index)) ? Rule::on : Rule::off;
}

int Scale::nearest (float midi, int previous) const
{
    const int input = int (std::floor (midi+.5f));
    const auto mode = rule (input);
    if (mode == Rule::down || mode == Rule::up)
    {
        const int direction = mode == Rule::down ? -1 : 1;
        for (int i = 1; i <= 12; ++i)
            if (rule (input+direction*i) == Rule::on) return input+direction*i;
        return -1;
    }

    // Ordinary excluded notes snap to the closest allowed pitch. Keep the
    // previous note near a tie, but never override a directional rule.
    float distance = 1000;
    int result = -1;
    for (int k = input-6; k <= input+6; ++k)
    {
        const float d = std::abs (float (k)-midi);
        if (d < distance && rule (k) == Rule::on) { result = k; distance = d; }
    }
    if (previous >= 0 && rule (previous) == Rule::on
        && std::abs (midi-float (previous)) <= distance+.12f) return previous;
    return result;
}

float Engine::morph (float midi, const Settings& s)
{
    return s.lowMorph * fade ((s.low-midi)/s.lowFade)
         + s.highMorph * fade ((midi-s.high)/s.highFade);
}

// Integrate a variable retune rate over this hop. At a new target the
// rate starts between 2x and zero, then returns to the normal tracking rate.
float Engine::onsetStep (float age, float step, float curve)
{
    const float elapsed = step - .01f*curve*std::exp (-age)*(1-std::exp (-step));
    return 1-std::exp (-elapsed);
}

// Estimate within-note movement before correction. Exclude jumps between
// registers and limit isolated tracking errors to half a semitone.
int PitchAdvice::update (float midi, float seconds)
{
    if (midi <= 0)
    {
        gap += seconds;
        if (gap > .08f) centre = 0;
        if (gap > 2) *this = {};
        return 0;
    }
    gap = 0;
    if (centre <= 0 || std::abs (midi-centre) > .85f)
    {
        centre = midi;
        return 0;
    }
    centre += (midi-centre)*(1-std::exp (-seconds/.08f));
    const float cents = std::clamp (100*(midi-centre),-50.f,50.f);
    variance += (cents*cents-variance)*(1-std::exp (-seconds/.6f));
    observations += seconds;
    if (observations < .5f) return 0;
    // Broader vibrato calls for a lower bandwidth to leave it audible.
    return 5*juce::roundToInt (std::clamp (35.f+3*std::sqrt (variance),35.f,150.f)/5);
}

float PitchController::advance (float goal, float duration, float inertia)
{
    // PID on a unit mass in retune-time units. Derivative on measurement
    // avoids kicks at note changes. Leak the integral to prevent windup.
    const float damping = std::exp2 ((inertia-50)*.03f);
    const int steps = std::max (1,int (std::ceil (duration*20)));
    const float dt = duration/float (steps);
    for (int i = 0; i < steps; ++i)
    {
        const float error = goal-position;
        integral += dt*(error-3*integral);
        velocity += dt*(4*error+.2f*integral-4*damping*velocity);
        position = std::clamp (position+dt*velocity,-12.f,12.f);
    }
    return position;
}

// Phase is the integral of frequency. Sample the controller in real time
// within the hop, including the changing onset rate, then use the mean
// frequency ratio for phase advance and the endpoint for bin placement.
float PitchController::meanRatio (float goal, float age, float duration, float curve, float inertia)
{
    constexpr int slices = 8;
    const float step = duration/slices;
    float previous = std::exp2 (position/12);
    float sum = 0;
    for (int i = 0; i < slices; ++i)
    {
        const float response = Engine::onsetStep (age + float (i)*step,step,curve);
        advance (goal,-std::log1p (-response),inertia);
        const float current = std::exp2 (position/12);
        sum += (previous+current)*.5f;
        previous = current;
    }
    return sum/slices;
}

int Engine::prepare (double sampleRate, bool threaded)
{
    oversampling = std::make_unique<Oversampling> (2,2,Oversampling::filterHalfBandFIREquiripple,true,true);
    oversampling->initProcessing (chunk);
    oversampling->reset();
    referencePos = synthesisPos = 0;
    rate = float (sampleRate)*4;
    const int order = std::clamp (int (std::round (std::log2 (rate * .043))), 11, 16);
    n = 1 << order;
    hop = n / 8;
    fft = std::make_unique<juce::dsp::FFT> (order);
    tracker.prepare (rate,threaded);
    targetAge = 0;
    detector.prepare (rate, {}, false);
    detector.setParameters (0, 0, 0, {});
    pos = traceSamples = 0;
    traceHead = 0;
    tracePaused = true;
    for (auto& point : trace) point = -9999;
    onsetAge = n;
    wasOnset = false;
    remaining = hop;
    controller = {};
    advice = {};
    vibrato = {};
    recommendedMs = 0;
    activeMs = retuneMs = 35;
    delta = rotation = protection = 0;
    detected = correction = guard = 0;
    target = locked = -1;
    // JUCE's host-rate Thiran delay aligns low frequencies but changes phase
    // near Nyquist. The FIR latency lies on the 4x grid, so pad the synthesis
    // ring by exact samples instead. Keep the same host latency for recall.
    const int converterLatency = juce::roundToInt (oversampling->getLatencyInSamples());
    oversampling->setUsingIntegerLatency (false);
    const int padding = converterLatency*4 - juce::roundToInt (4*oversampling->getLatencyInSamples());
    jassert (padding >= 0 && padding < 8);
    const int latency = n/4 + converterLatency;
    previousSpacing = 0;
    trail.assign (size_t (n),0);
    nextTrail.resize (size_t (n));
    mask.resize (size_t (n));
    harmonicOrder.resize (size_t (n/8+1));
    for (auto& c : channels)
    {
        c.reference.assign (size_t (latency),0);
        c.dry.assign (size_t (n), 0);
        c.ola.assign (size_t (n+padding), 0);
        c.bins.resize (size_t (n));
        c.shifted.resize (size_t (n));
    }
    scratch.resize (size_t (n));
    window.resize (size_t (n));
    energy.resize (size_t (n));
    matchGain = 1;
    benderGain.resize (size_t (n));
    envelope.resize (size_t (n));
    magnitudes.resize (size_t (n));
    phaseCorrection.assign (size_t (n), 0);
    for (int i = 0; i < n; ++i)
        window[size_t (i)] = .5f - .5f * std::cos (2*pi*float (i)/float (n));
    gain.reset (sampleRate, .01);
    wet.reset (sampleRate, .01);
    gain.setCurrentAndTargetValue (1);
    wet.setCurrentAndTargetValue (1);
    return latency;
}

void Engine::process (juce::AudioBuffer<float>& audio, const Settings& s)
{
    juce::ScopedNoDenormals noDenormals;
    if (!fft || audio.getNumChannels() == 0) return;
    const int count = std::min (2, audio.getNumChannels());
    wet.setTargetValue (s.bypass ? 0.f : s.mix*.01f);
    gain.setTargetValue (s.bypass ? 1.f : juce::Decibels::decibelsToGain (s.output));
    juce::dsp::AudioBlock<float> buffer (audio);
    for (int start = 0; start < audio.getNumSamples(); start += chunk)
    {
        const int length = std::min (chunk, audio.getNumSamples()-start);
        auto block = buffer.getSubBlock (size_t (start),size_t (length));
        // Only the correction travels through the rate converters. This
        // preserves the exact delayed recording for unvoiced audio and bypass.
        for (int ch = 0; ch < count; ++ch)
        {
            float* x = block.getChannelPointer (size_t (ch));
            auto& c = channels[size_t (ch)];
            for (int i = 0; i < length; ++i)
            {
                auto& delayed = c.reference[(referencePos+size_t (i))%c.reference.size()];
                c.original[size_t (i)] = delayed;
                x[i] = std::isfinite (x[i]) ? std::clamp (x[i],-32.f,32.f) : 0;
                delayed = x[i];
            }
        }
        referencePos = (referencePos+size_t (length))%channels[0].reference.size();
        auto up = oversampling->processSamplesUp (block);
        for (size_t i = 0; i < up.getNumSamples(); ++i)
        {
            const auto index = size_t (pos);
            float mid = 0;
            for (int ch = 0; ch < count; ++ch)
            {
                auto& c = channels[size_t (ch)];
                auto& x = up.getChannelPointer (size_t (ch))[i];
                mid += x;
                c.dry[index] = x;
                x = c.ola[synthesisPos];
                c.ola[synthesisPos] = 0;
            }
            mid /= float (count);
            tracker.push (mid);
            const auto hit = detector.process (mid).onset;
            if (hit && !wasOnset) onsetAge = 0;
            else if (onsetAge < n) ++onsetAge;
            wasOnset = hit;
            if (++pos == n) pos = 0;
            if (++synthesisPos == channels[0].ola.size()) synthesisPos = 0;
            if (--remaining == 0) { frame (count, s); remaining = hop; }
        }
        oversampling->processSamplesDown (block);
        for (int i = 0; i < length; ++i)
        {
            const float blend = wet.getNextValue(), trim = gain.getNextValue();
            for (int ch = 0; ch < count; ++ch)
            {
                auto& x = block.getChannelPointer (size_t (ch))[i];
                x = trim * (channels[size_t (ch)].original[size_t (i)] + blend*x);
            }
        }
    }
}

// Three-bin interpolation for a Hann-windowed partial.
float Engine::peakCentre (size_t k) const
{
    return float (k) + 2*(magnitudes[k+1]-magnitudes[k-1])
        / (magnitudes[k-1]+2*magnitudes[k]+magnitudes[k+1]+1.e-20f);
}

// A small F0 bias becomes an audible error when multiplied by a high order.
// Fit the grid to nearby low partials, keeping the tracker's octave decision.
// Bound the influence of a loud formant and reject neighbourhoods dominated
// by noise or by another partial.
float Engine::refineSpacing (float spacing, int top) const
{
    if (spacing < 3) return spacing;
    float total = 0, error = 0;
    for (int h = 1; h <= 12; ++h)
    {
        const float predicted = spacing*float (h);
        const int bin = juce::roundToInt (predicted);
        if (bin+4 >= top) break;
        size_t k = size_t (bin);
        if (magnitudes[k-1] > magnitudes[k]) --k;
        else if (magnitudes[k+1] > magnitudes[k]) ++k;
        const float peak = magnitudes[k];
        if (peak <= 1.e-8f || peak < magnitudes[k-1] || peak < magnitudes[k+1]) continue;
        const float distance = peakCentre (k)-predicted;
        const float limit = std::min (.22f*spacing, .45f+.005f*predicted);
        const float contrast = fade (1-(magnitudes[k-2]+magnitudes[k+2])/peak);
        const float weight = peak*float (h)*contrast*fade (1-std::abs (distance)/limit);
        error += weight*distance/float (h);
        total += weight;
    }
    return spacing + error/(total+1.e-12f);
}

// A ridge must be both narrow across frequency and persistent across time.
// Project each ridge back to the previous F0 grid, allowing one bin
// of residual drift. Do not carry history through silence or large jumps.
void Engine::separate (int top, float spacing, float selectivity)
{
    std::fill_n (mask.begin(),top+1,0.f);
    std::fill (nextTrail.begin(),nextTrail.end(),0.f);
    const bool continuous = spacing > 0 && std::abs (previousSpacing-spacing) < .12f*spacing;
    const float movement = continuous ? spacing-previousSpacing : 0;
    previousSpacing = spacing;
    if (spacing <= 0) { trail.swap (nextTrail); return; }
    const int flank = std::clamp (juce::roundToInt (spacing*.46f),2,5);
    const float floor = 1.e-7f * std::sqrt (energy[size_t (top+1)]) + 1.e-9f;
    for (int i = 2; i < top; ++i)
    {
        const size_t k = size_t (i);
        const float peak = magnitudes[k];
        if (peak < floor || peak < magnitudes[k-1] || peak <= magnitudes[k+1]) continue;
        // Measure several neighbouring bins. One coincident pair of noise
        // nulls should not make the central bin look like a partial.
        const auto skirt = [&] (int d)
        {
            return .5f*(magnitudes[size_t (std::max (0,i-d))]+magnitudes[size_t (i+d)]);
        };
        const float sides = flank >= 4 ? .5f*(skirt (flank)+skirt (flank-1)) : skirt (flank);
        const float contrast = peak / (sides+floor);
        const float narrow = fade ((contrast - 1.3f - 2.f*selectivity)/(1.f+selectivity));
        if (narrow <= 0) continue;
        const float centre = peakCentre (k);
        const int order = juce::roundToInt (centre/spacing);
        if (order < 1) continue;
        const float distance = std::abs (centre-float (order)*spacing);
        // Soften the grid for low fundamentals and pitch estimation error.
        // Never widen the tolerance to half the harmonic spacing at high
        // orders: that would classify any narrow whistle as a harmonic.
        const float tolerance = std::min (.23f*spacing, std::max (.55f,.09f*spacing+.001f*centre));
        const float agreement = 1-fade ((distance-tolerance)/(.46f*spacing-tolerance));
        if (agreement <= 0) continue;
        const int prior = juce::roundToInt (centre-float (order)*movement);
        float history = 0;
        if (continuous && prior > 0 && prior < top)
        {
            const auto j = size_t (prior);
            history = std::max ({trail[j-1],trail[j],trail[j+1]});
        }
        nextTrail[k] = std::min (8.f,history+1)*narrow*agreement;
        const float persistent = fade ((nextTrail[k] - 1.f - 2.f*selectivity)/(1.f+3.f*selectivity));
        if (persistent <= 0) continue;
        // Translate a peak and its Hann main lobe with one phase advance.
        // Competing peaks cannot double-count bins on a shared skirt.
        for (int j = std::max (1,i-2); j <= std::min (top-1,i+2); ++j)
        {
            const size_t bin = size_t (j);
            const float local = fade (magnitudes[bin]/(sides+floor));
            const float region = fade ((2.5f-std::abs (float (j)-centre))/.8f);
            const float weight = persistent*local*region*agreement;
            if (weight > mask[bin])
            {
                mask[bin] = weight;
                harmonicOrder[bin] = order;
            }
        }
    }
    trail.swap (nextTrail);
}

// Use Xuan's transient-relative phase slope and 24-band interpolation
// directly on ANG's shared FFT, avoiding a second lookahead and convolution.
void Engine::analysePhase (float depth)
{
    for (auto& angle : phaseCorrection) angle *= .92f;
    if (depth <= 0 || onsetAge < n/2 || onsetAge >= n/2+hop) return;
    const auto& bins = channels[0].bins;
    int anchor = n - onsetAge - 1;
    const auto& signal = channels[0].dry;
    for (int i = n/2-hop; i <= n/2+hop; ++i)
        if (std::abs (signal[size_t ((pos+i)%n)]) > std::abs (signal[size_t ((pos+anchor)%n)]))
            anchor = i;
    const double sign = signal[size_t ((pos+anchor)%n)] < 0 ? juce::MathConstants<double>::pi : 0;
    std::array<int,24> peaks {};
    const float top = std::min (12000.f, rate*.45f);
    const float step = rate / float (n);
    for (int i = 2; i < n/8-1 && float (i)*step < top; ++i)
    {
        const auto k = size_t (i);
        if (float (i)*step < 60 || magnitudes[k] < magnitudes[k-1] || magnitudes[k] <= magnitudes[k+1]) continue;
        auto& peak = peaks[size_t (std::clamp (int (24*std::log (float (i)*step/60)/std::log (top/60)),0,23))];
        if (!peak || magnitudes[k] > magnitudes[size_t (peak)]) peak = i;
    }
    xuan::Analysis analysis;
    const float largest = *std::max_element (magnitudes.begin(), magnitudes.begin()+n/8);
    constexpr double tau = juce::MathConstants<double>::twoPi;
    for (auto peak : peaks)
    {
        const auto k = size_t (peak);
        if (!peak || magnitudes[k] < .08f*largest) continue;
        const double angle = std::remainder (sign-tau*peak*anchor/n-std::arg (bins[k]), tau);
        const double slope = std::remainder (std::arg (bins[k+1])-std::arg (bins[k-1])+2*tau*anchor/n, tau);
        const float hz = float (peak)*step;
        analysis.targets[size_t (analysis.count++)] = { hz, std::max (step,hz*.025f),
            float (angle), float (-slope/(2*tau*step)) };
    }
    for (int i = 1; i < n/8; ++i)
        phaseCorrection[size_t (i)] = float (std::clamp (xuan::PhaseEngine::bandValue (i*double (step), analysis, false),
                                                        -2.61799, 2.61799));
}

void Engine::frame (int count, const Settings& s)
{
    const int half = n/8; // Original Nyquist, independent of the separation mask.
    const float estimate = tracker.estimate();
    // Two real signals share one complex FFT. Recover their positive
    // spectra using conjugate symmetry before applying linked processing.
    auto& left = channels[0];
    auto& right = channels[1];
    for (int i = 0; i < n; ++i)
    {
        const auto j = size_t ((pos+i)&(n-1));
        scratch[size_t (i)] = Complex (left.dry[j],count == 2 ? right.dry[j] : 0.f)*window[size_t (i)];
    }
    fft->perform (scratch.data(),left.bins.data(),false);
    if (count == 2)
        for (int i = 0; i <= half+5; ++i)
        {
            const auto k = size_t (i);
            const auto x = left.bins[k], y = std::conj (left.bins[size_t ((n-i)&(n-1))]);
            left.bins[k] = (x+y)*.5f;
            right.bins[k] = (x-y)*Complex (0,-.5f);
        }
    // One linked spectral envelope keeps the stereo image intact. Integrate
    // energy over roughly one harmonic spacing to suppress individual partials.
    energy[0] = 0;
    for (int i = 0; i <= half+5; ++i)
    {
        const auto k = size_t (i);
        const float power = std::norm (channels[0].bins[k]) + (count == 2 ? std::norm (channels[1].bins[k]) : 0.f);
        magnitudes[k] = std::sqrt (power);
        energy[k+1] = energy[k]+power;
    }
    const float step = rate/float (n);
    const float hz = refineSpacing (estimate/step,half)*step;
    const float midi = hz > 0 ? 69 + 12*std::log2 (hz/440) : 0;
    detected = hz;
    const int goal = hz > 0 ? s.nearest (midi,locked) : -1;
    if (goal != locked) targetAge = 0;
    target = locked = goal;
    const float seconds = float (hop)/rate;
    const int suggestion = advice.update (midi,seconds);
    if (suggestion > 0 || advice.observations <= 0) recommendedMs = suggestion;
    // Keep automation untouched. Only the controller clock follows the estimate.
    const float targetMs = recommendedMs > 0 ? float (recommendedMs) : 35.f;
    retuneMs += (targetMs-retuneMs)*(1-std::exp (-seconds/.15f));
    // Keep fast settings exact, even immediately after sustained vibrato.
    // Fade in the adaptive allowance from 20 to 60 ms, capped at 20%.
    const float allowance = .20f*fade ((s.speed-20.f)/40.f);
    const float movement = std::clamp ((retuneMs-35.f)/115.f,0.f,1.f);
    const float effectiveMs = std::clamp (s.speed*(1+allowance*movement),1.f,300.f);
    activeMs = effectiveMs;
    // Remove periodic motion from the PID error while correcting its centre.
    const float keep = s.vibrato > 0 ? vibrato.update (midi,goal,seconds)*s.vibrato*.01f : 0.f;
    if (s.vibrato <= 0 && vibrato.used > 0) vibrato = {};
    const float amount = goal >= 0 ? (float (goal)-midi+keep)*s.amount*.01f : 0;
    const float duration = seconds*1000/effectiveMs;
    float phaseRatio = 1;
    if (goal < 0) controller = {};
    else phaseRatio = controller.meanRatio (amount,targetAge,duration,s.curve,s.inertia);
    delta = hz > 0 ? controller.position+s.pitchShift : 0;
    targetAge = std::min (16.f,targetAge+duration);
    if (hz <= 0) rotation = 0;
    correction = delta*100;
    ++frames;
    // Hold the last graph through rests. Smooth only the plotted cents.
    if (hz <= 0) tracePaused = true;
    else
    {
        if (tracePaused)
        {
            visualCorrection = delta*100;
            traceSamples = 0;
            tracePaused = false;
        }
        visualCorrection += (delta*100-visualCorrection)*(1-std::exp (-seconds/.020f));
        traceSamples += hop;
    }
    if (traceSamples >= int (rate/30))
    {
        traceSamples -= int (rate/30);
        const int head = traceHead.load();
        trace[size_t (head)] = visualCorrection;
        traceHead = (head+1)%int (trace.size());
    }
    const float ratio = std::exp2 (delta/12);
    // Reuse the formant resampler. Only nonzero morph needs a tilt curve.
    const float gender = s.gender*.01f;
    const float formant = std::exp2 ((s.formantShift + morph (midi,s) + delta*(1-s.preserve*.01f))/12);
    const float shift = hz*(ratio-1)/step;
    const float phaseHz = hz*(phaseRatio*std::exp2 (s.pitchShift/12)-1);
    rotation = std::remainder (rotation + 2*pi*phaseHz*seconds,2*pi);
    if (s.amount <= 0 && std::abs (delta)<.0001f) rotation = 0;
    if (onsetAge >= hop && onsetAge < n-hop) protection = 1;
    else protection *= std::exp (-seconds/.024f);
    guard = protection*s.transient*.01f;
    const float blend = fade ((tracker.periodicity-.58f)/.24f)*(1-guard.load());
    separate (half,hz/step,s.separation*.01f);
    analysePhase (s.phase);
    const int radius = std::max (3, int (.65f*hz/step));
    for (int i = 0; i <= half; ++i)
        envelope[size_t (i)] = std::sqrt (energy[size_t (std::min (half,i+radius)+1)]
            - energy[size_t (std::max (0,i-radius))] + 1.e-7f*energy[size_t (half+1)] + 1.e-12f);
    for (int ch = 0; ch < count; ++ch)
        std::fill (channels[size_t (ch)].shifted.begin(),channels[size_t (ch)].shifted.end(),Complex {});
    // Bound the correction to the host passband, not the 4x FFT Nyquist.
    // The outer three bins leave room for the fractional shift kernel.
    const auto tuningWeight = [half] (float bin)
    {
        return fade ((float (half)-bin)/3.f);
    };
    const auto sampleEnvelope = [&] (float bin)
    {
        const float x = std::clamp (bin,0.f,float (half-1));
        const auto j = size_t (x);
        return envelope[j]+(x-float (j))*(envelope[j+1]-envelope[j]);
    };
    const bool bending = std::abs (gender) > 0 && blend > 0;
    float breathGain = 0;
    if (bending)
    {
        const float depth = std::abs (gender);
        const float width = depth*s.bandwidth*.01f;
        const float follow = s.registerFollow*.01f*fade ((hz-250)/500);
        const float voice = gender*s.glottal*.01f;
        const float corner = 700*std::exp2 (voice);
        const float knee = std::max (hz*ratio,80.f);
        breathGain = blend*(std::exp2 (depth*s.breath*.01f)-1);
        float before = 0, after = 0;
        for (int i = 1; i < half; ++i)
        {
            const auto k = size_t (i);
            if (mask[k] <= 0) continue;
            const float f = float (i)*step*ratio;
            // Smooth frequency regions approximate F1, F2 and F3. Reduce
            // lower-resonance displacement as harmonics become sparse.
            const float low = 1-fade ((f-700)/800);
            const float high = fade ((f-1700)/1100);
            const float warp = 3 + s.warp*.01f*(-.43f+.34f*low-.37f*high);
            const float source = float (i)*ratio/formant;
            const float x = source*std::exp2 (-gender*warp*(1-low*follow)/12);
            float desired = sampleEnvelope (x);
            if (std::abs (width) > 0)
            {
                const float span = std::max (float (radius),(.04f*f+60)/step);
                const float neighbours = .5f*(sampleEnvelope (x-span)+sampleEnvelope (x+span));
                desired += .5f*width*(neighbours-desired);
            }
            // Ratio of two glottal low-pass envelopes, plus independent
            // first-harmonic emphasis relative to the rest of the source.
            const float roll = std::sqrt ((1+f*f/490000)/(1+f*f/(corner*corner)));
            const float h1 = 1-fade ((f/knee-1)/.8f);
            const float colourGain = std::clamp (desired/envelope[k]*roll*std::exp2 (-.45f*voice*h1),.25f,4.f);
            benderGain[k] = colourGain;
            const float base = std::clamp (sampleEnvelope (source)/envelope[k],.25f,4.f);
            const float weight = mask[k]*tuningWeight (float (i))*tuningWeight (f/step);
            const float power = magnitudes[k]*magnitudes[k]*weight*f*f/(f*f+40000);
            before += power*base*base;
            after += power*colourGain*colourGain;
        }
        const float compensation = std::clamp (std::sqrt ((before+1.e-12f)/(after+1.e-12f)),.5f,2.f);
        matchGain += (compensation-matchGain)*(1-std::exp (-seconds/.045f));
    }
    else matchGain = 1;
    int last = -1, offset = 0;
    Complex phasor {};
    std::array<float,4> kernel {};
    float fraction = 0;
    for (int i = 0; i <= half; ++i)
    {
        const auto k = size_t (i);
        const float frequency = float (i)*step;
        const float harmonicWeight = mask[k]*tuningWeight (float (i));
        if (std::abs (breathGain) > 0 && frequency > 1200)
        {
            const float noiseGain = breathGain*(1-mask[k])*tuningWeight (float (i))*fade ((frequency-1200)/1800);
            for (int ch = 0; ch < count; ++ch)
            {
                auto& c = channels[size_t (ch)];
                c.shifted[k] += c.bins[k]*noiseGain;
            }
        }
        if (harmonicWeight <= 0) continue;
        const int harmonic = harmonicOrder[k];
        if (harmonic != last)
        {
            // Cubic Lagrange interpolation handles fractional-bin motion.
            // Alternate signs reference the phase to the window centre;
            // adjacent offsets then meet continuously at integer crossings.
            const float displacement = shift*float (harmonic);
            offset = int (std::floor (displacement));
            fraction = displacement-float (offset);
            const float t = fraction;
            kernel = { t*(1-t)*(2-t)/6, (1+t)*(1-t)*(2-t)/2,
                      -(1+t)*t*(2-t)/2, -(1+t)*t*(1-t)/6 };
            phasor = std::polar (1.f, rotation*float (harmonic));
            if (offset % 2 != 0) phasor = -phasor;
            last = harmonic;
        }
        const int dest = i + offset;
        float tuned = 0, colour = 1;
        if (dest > 0 && dest < half && blend > 0)
        {
            // Subtract only what can be reinserted below host Nyquist.
            tuned = blend*harmonicWeight*tuningWeight (float (dest)+fraction);
            colour = bending ? benderGain[k]*(1+(matchGain-1)*s.levelMatch*.01f)
                             : sampleEnvelope (float (i)*ratio/formant)/envelope[k];
            colour = std::clamp (colour,.25f,4.f);
        }
        const float angle = phaseCorrection[k]*s.phase*.01f;
        const auto align = std::abs (angle) > .0001f ? std::polar (1.f, angle) : Complex (1,0);
        for (int ch = 0; ch < count; ++ch)
        {
            auto& c = channels[size_t (ch)];
            const auto value = c.bins[k]*align;
            // Subtract the original harmonic only. Noise remains in the
            // latency-matched host-rate reference, even between harmonics.
            c.shifted[k] += (value-c.bins[k])*harmonicWeight - value*tuned;
            if (tuned > 0)
            {
                const auto shifted = value*phasor*(tuned*colour);
                for (int tap = 0; tap < 4; ++tap)
                {
                    const int out = dest+tap-1;
                    if (out > 0 && out < half) c.shifted[size_t (out)] += shifted*kernel[size_t (tap)];
                }
            }
        }
    }
    for (int i = 1; i <= half; ++i)
    {
        const auto k = size_t (i);
        const auto r = count == 2 ? Complex (0,1)*right.shifted[k] : Complex {};
        left.shifted[size_t (n-i)] = std::conj (left.shifted[k]-r);
        left.shifted[k] += r;
    }
    fft->perform (left.shifted.data(),scratch.data(),true);
    // Leave the oldest padding samples untouched until the next read.
    const auto ringSize = left.ola.size();
    size_t j = (synthesisPos + ringSize - size_t (n)) % ringSize;
    for (int i = 0; i < n; ++i)
    {
        const auto value = scratch[size_t (i)]*(window[size_t (i)]/3);
        left.ola[j] += value.real();
        if (count == 2) right.ola[j] += value.imag();
        if (++j == ringSize) j = 0;
    }
}
}
