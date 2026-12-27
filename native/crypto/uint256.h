// Copyright (c) 2009-2010 Satoshi Nakamoto
// Copyright (c) 2009-2014 The Bitcoin Core developers
// Distributed under the MIT software license, see THIRD_PARTY_NOTICES.
//
// Reduced to the 32-byte seed blob the VerusHash key uses.

#ifndef BITCOIN_UINT256_H
#define BITCOIN_UINT256_H

#include <cstdint>
#include <cstring>

class uint256 {
public:
    uint256() { memset(data, 0, sizeof(data)); }

    void SetNull() { memset(data, 0, sizeof(data)); }

    friend inline bool operator==(const uint256& a, const uint256& b) {
        return memcmp(a.data, b.data, sizeof(a.data)) == 0;
    }

    friend inline bool operator!=(const uint256& a, const uint256& b) {
        return !(a == b);
    }

    unsigned char* begin() { return data; }

    const unsigned char* begin() const { return data; }

private:
    uint8_t data[32];
};

#endif // BITCOIN_UINT256_H
