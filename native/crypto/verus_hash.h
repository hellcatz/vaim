// (C) 2018 Michael Toutonghi
// Distributed under the MIT software license, see THIRD_PARTY_NOTICES.

/*
This provides the PoW hash function for Verus, enabling CPU mining.
*/
#ifndef VERUS_HASH_H_
#define VERUS_HASH_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>

#include "uint256.h"
#include "crypto/verus_clhash.h"

extern "C"
{
#include "crypto/haraka.h"
#include "crypto/haraka_portable.h"
}

class CVerusHashV2
{
    public:
        static void (*haraka512Function)(unsigned char *out, const unsigned char *in);
        static void (*haraka512KeyedFunction)(unsigned char *out, const unsigned char *in, const u128 *rc);
        static void (*haraka256Function)(unsigned char *out, const unsigned char *in);

        static void init();

        verusclhasher vclh;

        CVerusHashV2(int solutionVersion=SOLUTION_VERUSHHASH_V2_3) : vclh(VERUSKEYSIZE, solutionVersion) {
            // we must have allocated key space, or can't run
            if (!verusclhasher_key.get())
            {
                printf("ERROR: failed to allocate hash buffer - terminating\n");
                assert(false);
            }
        }

        CVerusHashV2 &Write(const unsigned char *data, size_t len);

        inline CVerusHashV2 &Reset()
        {
            curBuf = buf1;
            result = buf2;
            curPos = 0;
            std::fill(buf1, buf1 + sizeof(buf1), 0);
            return *this;
        }

        // chains Haraka256 from 32 bytes to fill the key
        static u128 *GenNewCLKey(unsigned char *seedBytes32)
        {
            unsigned char *key = (unsigned char *)verusclhasher_key.get();
            verusclhash_descr *pdesc = (verusclhash_descr *)verusclhasher_descr.get();
            int size = pdesc->keySizeInBytes;
            int refreshsize = verusclhasher::keymask(size) + 1;
            // skip keygen if it is the current key
            if (pdesc->seed != *((uint256 *)seedBytes32))
            {
                // generate a new key by chain hashing with Haraka256 from the last curbuf
                int n256blks = size >> 5;
                int nbytesExtra = size & 0x1f;
                unsigned char *pkey = key;
                unsigned char *psrc = seedBytes32;
                for (int i = 0; i < n256blks; i++)
                {
                    (*haraka256Function)(pkey, psrc);
                    psrc = pkey;
                    pkey += 32;
                }
                if (nbytesExtra)
                {
                    unsigned char buf[32];
                    (*haraka256Function)(buf, psrc);
                    memcpy(pkey, buf, nbytesExtra);
                }
                pdesc->seed = *((uint256 *)seedBytes32);
                memcpy(key + size, key, refreshsize);
            }
            else
            {
                memcpy(key, key + size, refreshsize);
            }

            memset((unsigned char *)key + (size + refreshsize), 0, size - refreshsize);
            return (u128 *)key;
        }

        inline unsigned char *CurBuffer()
        {
            return curBuf;
        }

    private:
        // only buf1, the first source, needs to be zero initialized
        alignas(32) unsigned char buf1[64] = {0}, buf2[64];
        unsigned char *curBuf = buf1, *result = buf2;
        size_t curPos = 0;
};

#endif
